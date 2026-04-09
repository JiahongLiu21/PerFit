import argparse
import json
import os
import random
import warnings

import numpy as np
import pyreft
import torch
import transformers
from datasets import Dataset
from pyreft import ReftDataCollator, parse_positions
from transformers import AutoModelForCausalLM, AutoTokenizer

from lib.reft_module import LampReftGenerationDataset
from lib.utils import extractors, get_first_k_tokens, name2taskid

SUPPORTED_TASKS = {"movie_tagging", "news_categorize", "news_headline"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def strip_prompt(full_text, prompt):
    if full_text.startswith(prompt):
        return full_text[len(prompt):].strip()
    return full_text.strip()


class Trainer:
    def __init__(self, args):
        self.args = args
        self.model_ref = args.model_path or args.model_name
        self.model_name = args.model_name
        self.pred_all = []
        os.makedirs(self.args.run_dir, exist_ok=True)
        with open(os.path.join(self.args.run_dir, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
        self._init_tokenizer()
        self._init_model()
        self._load_prompt_templates()
        self._load_data()
        self.extract_article = extractors[self.args.task_name]

    def _init_tokenizer(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_ref, padding_side="right", trust_remote_code=True)
        if self.tokenizer.eos_token is None:
            self.tokenizer.eos_token = "</s>"
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def _init_model(self):
        self.base_model = AutoModelForCausalLM.from_pretrained(
            self.model_ref,
            local_files_only=False,
            device_map="cuda",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        self.base_model.config.use_cache = False
        self.base_model.config.pad_token_id = self.tokenizer.pad_token_id
        self.base_model.config.eos_token_id = self.tokenizer.eos_token_id
        self.base_model.config.bos_token_id = self.tokenizer.bos_token_id
        self.intervene_layer = [int(layer) for layer in self.args.intervene_layer.split(";") if layer]
        if "+" in self.args.positions and not self.args.share_weights:
            self.intervene_layer += self.intervene_layer
        self.num_interventions = len(self.intervene_layer)
        self.training_arguments = transformers.TrainingArguments(
            output_dir=os.path.join(self.args.run_dir, "outputs"),
            per_device_train_batch_size=self.args.batch_size,
            gradient_accumulation_steps=1,
            optim="adamw_torch",
            num_train_epochs=self.args.max_epoch,
            save_steps=10**9,
            logging_steps=50,
            learning_rate=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
            bf16=True,
            max_grad_norm=0.3,
            warmup_ratio=self.args.warmup_ratio,
            group_by_length=True,
            lr_scheduler_type="linear",
            report_to="none",
        )

    def _load_prompt_templates(self):
        with open("./configs/prompt.json", "r") as f:
            self.prompt_template = json.load(f)

    def _load_data(self):
        with open(f"./data/{self.args.task_name}/{self.args.data_type}.json", "r") as f:
            self.test_data = json.load(f)

    def prepare_training_data(self, user_data):
        rows = []
        template = self.prompt_template[self.args.task_name]
        for sample in user_data["profile"]:
            compact = {k: get_first_k_tokens(str(v), 768) for k, v in sample.items()}
            rows.append(
                {
                    "prompt": template["OPPU_input"].format(**compact),
                    "full_prompt": template["OPPU_full"].format(**compact),
                }
            )
        return rows

    def create_dataset(self, rows):
        dataset = Dataset.from_list(rows)
        return LampReftGenerationDataset(
            task=None,
            data_path=None,
            dataset=dataset,
            tokenizer=self.tokenizer,
            prompt_field="prompt",
            full_field="full_prompt",
            cutoff_len=self.args.cut_off,
            **{"num_interventions": self.num_interventions, "position": self.args.positions, "share_weights": self.args.share_weights},
        )

    def prepare_test_data(self, user_data):
        prompts = []
        ids = []
        template = self.prompt_template[self.args.task_name]["prompt"]
        for sample in user_data["query"]:
            article = self.extract_article(sample["input"])
            prompts.append(template.format(article))
            ids.append(sample["id"])
        return prompts, ids

    def create_trainer(self, reft_model, train_dataset):
        data_collator = ReftDataCollator(
            data_collator=transformers.DataCollatorForSeq2Seq(
                self.tokenizer,
                pad_to_multiple_of=8,
                return_tensors="pt",
                padding=True,
            )
        )
        return pyreft.ReftTrainerForCausalLM(
            model=reft_model,
            train_dataset=train_dataset,
            args=self.training_arguments,
            data_collator=data_collator,
        )

    def generate_response(self, reft_model, prompt_text):
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        first_n, last_n = parse_positions(self.args.positions)
        unit_locations = torch.IntTensor(
            [
                pyreft.get_intervention_locations(
                    last_position=inputs["input_ids"].shape[-1],
                    first_n=first_n,
                    last_n=last_n,
                    pad_mode="last",
                    num_interventions=self.num_interventions,
                    share_weights=self.args.share_weights,
                )
            ]
        ).permute(1, 0, 2).tolist()
        with torch.no_grad():
            with torch.autocast(device_type="cuda"):
                _, reft_response = reft_model.generate(
                    inputs,
                    unit_locations={"sources->base": (None, unit_locations)},
                    intervene_on_prompt=True,
                    max_new_tokens=200,
                    do_sample=True,
                    temperature=0.1,
                    top_k=10,
                    top_p=0.9,
                    eos_token_id=self.tokenizer.eos_token_id,
                    early_stopping=True,
                )
        return self.tokenizer.decode(reft_response[0], skip_special_tokens=True)

    def process_user(self, index):
        reft_model = pyreft.ReftModel.load(self.args.task_reft, self.base_model)
        for _, intervention in reft_model.interventions.items():
            if intervention.__class__.__name__ == "GlobalLocalUnOrthIterativeLoreftIntervention":
                intervention.enable_local_update()
                intervention.freeze_global_params()
            else:
                warnings.warn(f"Unhandled intervention type: {intervention.__class__.__name__}")

        train_rows = self.prepare_training_data(self.test_data[index])
        train_dataset = self.create_dataset(train_rows)
        trainer = self.create_trainer(reft_model, train_dataset)
        trainer.train()

        reft_model.model.eval()
        reft_model.set_device("cuda")
        for _, intervention in reft_model.interventions.items():
            intervention.eval()

        prompts, ids = self.prepare_test_data(self.test_data[index])
        for prompt, qid in zip(prompts, ids):
            full_text = self.generate_response(reft_model, prompt)
            self.pred_all.append({"id": qid, "output": strip_prompt(full_text, prompt)})

        del trainer
        del train_dataset
        del reft_model
        torch.cuda.empty_cache()

    def save_predictions(self):
        output = {
            "task": name2taskid[self.args.task_name],
            "golds": self.pred_all,
            "model": self.model_name,
        }
        output_path = os.path.join(self.args.run_dir, "predictions.json")
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)
        return output_path

    def run(self):
        for idx in range(len(self.test_data)):
            self.process_user(idx)
        output_path = self.save_predictions()
        print("PREDICTIONS_JSON", output_path)


def parse_args():
    parser = argparse.ArgumentParser(description="PerFit stage-2 personalized ReFT")
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--model_path", type=str, default="")
    parser.add_argument("--task_name", type=str, required=True, choices=sorted(SUPPORTED_TASKS))
    parser.add_argument("--task_reft", type=str, required=True)
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--data_type", type=str, default="user_top_100_history")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--cut_off", type=int, default=2048)
    parser.add_argument("--max_epoch", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--intervene_layer", type=str, required=True)
    parser.add_argument("--positions", type=str, required=True)
    parser.add_argument("--share_weights", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    runner = Trainer(args)
    runner.run()


if __name__ == "__main__":
    main()
