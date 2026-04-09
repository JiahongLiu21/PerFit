import argparse
import json
import os
from pathlib import Path

import pyreft
import torch
import transformers
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from pyreft import ReftDataCollator

from lib.reft_module import LampReftGenerationDataset, GlobalLocalUnOrthIterativeLoreftIntervention
from lib.utils import extractors, get_first_k_tokens

SUPPORTED_TASKS = {"movie_tagging", "news_categorize", "news_headline"}


def parse_args():
    parser = argparse.ArgumentParser(description="PerFit stage-1 task ReFT training")
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--model_path", type=str, default="")
    parser.add_argument("--task_name", type=str, required=True, choices=sorted(SUPPORTED_TASKS))
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--cut_off", type=int, default=2048)
    parser.add_argument("--max_epoch", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--low_rank_dimension", type=int, required=True)
    parser.add_argument("--user_low_rank_dimension", type=int, required=True)
    parser.add_argument("--intervene_layer", type=str, required=True)
    parser.add_argument("--positions", type=str, required=True)
    parser.add_argument("--share_weights", action="store_true")
    parser.add_argument("--use_alpha", type=int, default=0)
    parser.add_argument("--update_local", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    return parser.parse_args()


class ModelManager:
    def __init__(self, args):
        self.args = args
        self.model_ref = args.model_path or args.model_name
        self.tokenizer = None
        self.base_model = None
        self.reft_model = None
        self.num_interventions = 0

    def setup_tokenizer(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_ref, padding_side="right", trust_remote_code=True)
        if self.tokenizer.eos_token is None:
            self.tokenizer.eos_token = "</s>"
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        return self.tokenizer

    def setup_base_model(self):
        self.base_model = AutoModelForCausalLM.from_pretrained(
            self.model_ref,
            local_files_only=False,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        self.base_model.config.use_cache = False
        self.base_model.config.pad_token_id = self.tokenizer.pad_token_id
        self.base_model.config.eos_token_id = self.tokenizer.eos_token_id
        self.base_model.config.bos_token_id = self.tokenizer.bos_token_id
        return self.base_model

    def setup_reft_model(self):
        intervene_layer = [int(layer) for layer in self.args.intervene_layer.split(";") if layer]
        if "+" in self.args.positions and not self.args.share_weights:
            intervene_layer += intervene_layer
        representations = []
        for layer in intervene_layer:
            representations.append(
                {
                    "layer": layer,
                    "component": "block_output",
                    "low_rank_dimension": self.args.low_rank_dimension,
                    "intervention": GlobalLocalUnOrthIterativeLoreftIntervention(
                        embed_dim=self.base_model.config.hidden_size,
                        low_rank_dimension=self.args.low_rank_dimension,
                        dropout=0.05,
                        user_low_rank_dimension=self.args.user_low_rank_dimension,
                        update_local=self.args.update_local,
                        use_alpha=self.args.use_alpha,
                    ),
                }
            )
        self.num_interventions = len(representations)
        reft_config = pyreft.ReftConfig(representations=representations)
        self.reft_model = pyreft.get_reft_model(self.base_model, reft_config)
        self.reft_model.print_trainable_parameters()
        return self.reft_model

    def setup_trainer(self, train_dataset):
        training_args = transformers.TrainingArguments(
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
        data_collator = ReftDataCollator(
            data_collator=transformers.DataCollatorForSeq2Seq(
                self.tokenizer,
                pad_to_multiple_of=8,
                return_tensors="pt",
                padding=True,
            )
        )
        trainer = pyreft.ReftTrainerForCausalLM(
            model=self.reft_model,
            train_dataset=train_dataset,
            args=training_args,
            data_collator=data_collator,
        )
        for name, module in trainer.model.named_modules():
            if "norm" in name:
                module.to(torch.float32)
        return trainer

    def save_model(self, output_path):
        self.reft_model.set_device("cpu")
        self.reft_model.save(
            save_directory=output_path,
            save_to_hf_hub=False,
            hf_repo_name=f"reft-{Path(output_path).name}",
        )


class DataProcessor:
    def __init__(self, task_name):
        self.task_name = task_name
        self.extract_article = extractors[task_name]
        self.prompt_template = None
        self.train_data = None

    def load(self):
        with open(f"./data/{self.task_name}/user_others.json", "r") as f:
            self.train_data = json.load(f)
        with open("./configs/prompt.json", "r") as f:
            self.prompt_template = json.load(f)

    def process_train_data(self):
        rows = []
        template = self.prompt_template[self.task_name]
        for user in self.train_data:
            for sample in user["query"]:
                article = get_first_k_tokens(self.extract_article(sample["input"]), 768)
                rows.append(
                    {
                        "prompt": template["prompt"].format(article),
                        "full_prompt": template["full_prompt"].format(article, sample["gold"]),
                    }
                )
        return rows

    def create_dataset(self, rows, tokenizer, cutoff_len, num_interventions, positions, share_weights):
        dataset = Dataset.from_list(rows)
        return LampReftGenerationDataset(
            task=None,
            data_path=None,
            dataset=dataset,
            tokenizer=tokenizer,
            prompt_field="prompt",
            full_field="full_prompt",
            cutoff_len=cutoff_len,
            **{"num_interventions": num_interventions, "position": positions, "share_weights": share_weights},
        )


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.run_dir, exist_ok=True)
    os.makedirs(os.path.join(args.run_dir, "ckpt"), exist_ok=True)
    with open(os.path.join(args.run_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    model_manager = ModelManager(args)
    tokenizer = model_manager.setup_tokenizer()
    model_manager.setup_base_model()
    model_manager.setup_reft_model()

    data_processor = DataProcessor(args.task_name)
    data_processor.load()
    rows = data_processor.process_train_data()
    train_dataset = data_processor.create_dataset(
        rows,
        tokenizer,
        args.cut_off,
        model_manager.num_interventions,
        args.positions,
        args.share_weights,
    )
    trainer = model_manager.setup_trainer(train_dataset)
    model_manager.reft_model.model.config.use_cache = False
    trainer.train()

    ckpt_path = os.path.join(args.run_dir, "ckpt", f"k0-{args.task_name}-{args.task_name}-task_reft_ckpt")
    model_manager.save_model(ckpt_path)
    print("TASK_REFT_CKPT", ckpt_path)


if __name__ == "__main__":
    main()
