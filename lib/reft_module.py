import copy
from collections import OrderedDict

import pyreft
import torch
from pyvene import DistributedRepresentationIntervention, SourcelessIntervention, TrainableIntervention
from transformers.activations import ACT2FN

IGNORE_INDEX = -100


class LampReftGenerationDataset(pyreft.ReftDataset):
    """
    A ReftGenerationDataset contains an instruction and a
    completion for each data item. We intervene on a prefix + suffix
    of *only the instruction*. This is suitable for generation tasks
    where you don't want inference overhead during decoding.

    Remember to pass in the prompt_field and completion_field as kwargs.
    """

    def __init__(self, *args, **kwargs):
        self.cutoff_len = kwargs["cutoff_len"]
        super().__init__(*args, **kwargs)

    def preprocess(self, kwargs):
        self.prompt_field = kwargs["prompt_field"]
        self.full_field = kwargs["full_field"]

    def tokenize(self, data_item):
        result = {}

        prompt_ids = self.tokenizer(
            data_item[self.prompt_field],
            max_length=self.cutoff_len,
            truncation=True,
            return_tensors="pt",
        )["input_ids"][0]
        base_prompt_length = len(prompt_ids)
        last_position = base_prompt_length - 1

        full_input = data_item[self.full_field] + self.tokenizer.eos_token
        input_ids = self.tokenizer(
            full_input,
            max_length=self.cutoff_len,
            truncation=True,
            return_tensors="pt",
        )["input_ids"][0]
        result["input_ids"] = input_ids

        output_ids = copy.deepcopy(input_ids)
        output_ids[:base_prompt_length] = IGNORE_INDEX
        result["labels"] = output_ids

        return result, last_position


class LowRankRotateLayer(torch.nn.Module):
    """A linear transformation with orthogonal initialization."""

    def __init__(self, n, m, init_orth=True):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(n, m), requires_grad=True)
        if init_orth:
            torch.nn.init.orthogonal_(self.weight)

    def forward(self, x):
        return torch.matmul(x.to(self.weight.dtype), self.weight)


class GlobalLocalUnOrthIterativeLoreftIntervention(
    SourcelessIntervention,
    TrainableIntervention,
    DistributedRepresentationIntervention,
):
    """
    GlobalLocalLoreftIntervention(h) = h + R^T ((Wh + b) − Rh) + R_u^T ((W_u h + b_u) − Rh_u)
    where R is an orthogonal matrix, W and b are trainable parameters,
    and R_u and b_u are trainable parameters for the local component
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs, keep_last_dim=True)

        self.embed_dim = self.embed_dim
        self.low_rank_dimension = kwargs["low_rank_dimension"]
        self.user_low_rank_dimension = kwargs.get("user_low_rank_dimension", self.low_rank_dimension)
        self.use_alpha = kwargs.get("use_alpha", False)
        self.update_local = kwargs.get("update_local", False)

        self.global_param = torch.nn.ModuleDict(
            {
                "linear": torch.nn.Linear(self.embed_dim, self.low_rank_dimension, dtype=torch.bfloat16),
                "rotate": LowRankRotateLayer(self.embed_dim, self.low_rank_dimension, init_orth=True),
            }
        )

        self.local_param = torch.nn.ModuleDict(
            {
                "linear": torch.nn.Linear(self.embed_dim, self.user_low_rank_dimension, dtype=torch.bfloat16),
                "rotate": LowRankRotateLayer(self.embed_dim, self.user_low_rank_dimension, init_orth=True),
            }
        )

        self.global_param["rotate"] = torch.nn.utils.parametrizations.orthogonal(self.global_param["rotate"])
        self.local_param["rotate"] = torch.nn.utils.parametrizations.orthogonal(self.local_param["rotate"])

        self.alpha = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16), requires_grad=True)

        self.dropout = torch.nn.Dropout(kwargs.get("dropout", 0.0))
        self.act_fn = ACT2FN["linear"] if "act_fn" not in kwargs or kwargs["act_fn"] is None else ACT2FN[kwargs["act_fn"]]

    def forward(self, base, source=None, subspaces=None):
        dtype = self.global_param["linear"].weight.dtype
        orig_dtype = base.dtype
        base = base.to(dtype)

        global_transformed = self.act_fn(self.global_param["linear"](base))
        global_rotated = self.global_param["rotate"](base).to(dtype)
        global_diff = global_transformed - global_rotated
        global_output = torch.matmul(global_diff, self.global_param["rotate"].weight.T.to(dtype))
        alpha = self.alpha if self.update_local and self.use_alpha else torch.ones(2, dtype=dtype)
        global_output = alpha[0] * global_output
        output = base + global_output

        if self.update_local:
            local_transformed = self.act_fn(self.local_param["linear"](output))
            local_rotated = self.local_param["rotate"](output).to(dtype)
            local_diff = local_transformed - local_rotated
            local_output = torch.matmul(local_diff, self.local_param["rotate"].weight.T.to(dtype))
            local_output = alpha[1] * local_output
            output = output + local_output

        return self.dropout(output.to(orig_dtype))

    def state_dict(self, *args, **kwargs):
        state_dict = OrderedDict()

        for k, v in self.global_param["linear"].state_dict().items():
            state_dict[f"global_param.linear.{k}"] = v
        state_dict["global_param.rotate.weight"] = self.global_param["rotate"].weight.data

        for k, v in self.local_param["linear"].state_dict().items():
            state_dict[f"local_param.linear.{k}"] = v
        state_dict["local_param.rotate.weight"] = self.local_param["rotate"].weight.data

        state_dict["update_local"] = self.update_local
        state_dict["user_low_rank_dimension"] = self.user_low_rank_dimension
        state_dict["alpha"] = self.alpha.data
        state_dict["use_alpha"] = self.use_alpha

        return state_dict

    def load_state_dict(self, state_dict, *args, **kwargs):
        global_linear_state = {
            k.replace("global_param.linear.", ""): v
            for k, v in state_dict.items()
            if k.startswith("global_param.linear.")
        }
        self.global_param["linear"].load_state_dict(global_linear_state, strict=False)

        global_rotate_weight = state_dict["global_param.rotate.weight"].to(self.global_param["linear"].weight.device)
        global_out_features = global_rotate_weight.shape[-1]
        global_rotate_layer = LowRankRotateLayer(self.embed_dim, global_out_features, init_orth=True).to(
            self.global_param["linear"].weight.device
        )
        global_rotate_layer.weight.data = global_rotate_weight
        self.global_param["rotate"] = torch.nn.utils.parametrizations.orthogonal(global_rotate_layer)

        assert torch.allclose(self.global_param["rotate"].weight, global_rotate_weight, atol=1e-5), "Global rotate weight loading failed"

        self.user_low_rank_dimension = state_dict.get("user_low_rank_dimension", 8)
        self.local_param = torch.nn.ModuleDict(
            {
                "linear": torch.nn.Linear(self.embed_dim, self.user_low_rank_dimension, dtype=torch.bfloat16),
                "rotate": LowRankRotateLayer(self.embed_dim, self.user_low_rank_dimension, init_orth=True),
            }
        )

        local_linear_state = {
            k.replace("local_param.linear.", ""): v
            for k, v in state_dict.items()
            if k.startswith("local_param.linear.")
        }
        self.local_param["linear"].load_state_dict(local_linear_state, strict=False)

        local_rotate_weight = state_dict["local_param.rotate.weight"].to(self.local_param["linear"].weight.device)
        local_rotate_layer = LowRankRotateLayer(self.embed_dim, self.user_low_rank_dimension, init_orth=True).to(
            self.local_param["linear"].weight.device
        )
        local_rotate_layer.weight.data = local_rotate_weight
        self.local_param["rotate"] = local_rotate_layer

        self.local_param["rotate"] = torch.nn.utils.parametrizations.orthogonal(self.local_param["rotate"])
        assert torch.allclose(self.local_param["rotate"].weight, local_rotate_weight, atol=1e-5), "Local rotate weight loading failed"

        self.update_local = state_dict["update_local"]
        if "use_alpha" in state_dict:
            self.use_alpha = state_dict["use_alpha"]
        if "alpha" in state_dict:
            self.alpha.data = state_dict["alpha"].to(self.alpha.device)

    def freeze_global_params(self):
        for module in self.global_param.values():
            for param in module.parameters():
                param.requires_grad = False

    def enable_local_update(self):
        self.update_local = True

    def get_alpha(self):
        return self.alpha.data
