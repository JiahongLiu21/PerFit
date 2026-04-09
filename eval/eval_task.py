import argparse
import json
from evaluation import LaMPEvaluation

parser = argparse.ArgumentParser()
parser.add_argument('--golds_json', required=True)
parser.add_argument('--preds_json', required=True)
parser.add_argument('--task_name', required=True)
parser.add_argument('--output_file', required=True)

if __name__ == '__main__':
    args = parser.parse_args()
    evaluator = LaMPEvaluation(single_gold_json_file_addr=args.golds_json)
    results = evaluator.evaluate_task(args.preds_json, args.task_name)
    with open(args.output_file, 'w') as f:
        json.dump(results, f)
