import json
import os
import sys

os.environ['HF_EVALUATE_OFFLINE'] = '1'

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import evaluate

def postprocess_text_classification(preds, labels):
    preds = [str(pred).strip() for pred in preds]
    labels = [str(label).strip() for label in labels]
    return preds, labels

def postprocess_text_generation(preds, labels):
    preds = [pred.strip() for pred in preds]
    labels = [[label.strip()] for label in labels]
    return preds, labels

def create_metric_f1_accuracy(all_labels):
    f1_metric = evaluate.load('./eval/metrics/f1/f1.py')
    accuracy_metric = evaluate.load('./eval/metrics/accuracy/accuracy.py')

    def create_mapping(x):
        try:
            return all_labels.index(x)
        except ValueError:
            return -1

    def compute_metrics(decoded_preds, decoded_labels):
        decoded_preds, decoded_labels = postprocess_text_classification(decoded_preds, decoded_labels)
        decoded_preds = [create_mapping(x) for x in decoded_preds]
        decoded_labels = [create_mapping(x) for x in decoded_labels]
        result_acc = accuracy_metric.compute(predictions=decoded_preds, references=decoded_labels)
        result_f1 = f1_metric.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            labels=list(range(len(all_labels))),
            average='macro',
        )
        return {'accuracy': result_acc['accuracy'], 'f1': result_f1['f1']}

    return compute_metrics

def create_metric_rouge():
    rouge_metric = evaluate.load('./eval/metrics/rouge/rouge.py')

    def compute_metrics(decoded_preds, decoded_labels):
        decoded_preds, decoded_labels = postprocess_text_generation(decoded_preds, decoded_labels)
        result_rouge = rouge_metric.compute(predictions=decoded_preds, references=decoded_labels)
        return {'rouge-1': result_rouge['rouge1'], 'rouge-L': result_rouge['rougeL']}

    return compute_metrics

class LaMPEvaluation:
    def __init__(self, single_gold_json_file_addr=None):
        if not single_gold_json_file_addr:
            raise ValueError('single_gold_json_file_addr is required')
        self.tasks_golds = {}
        with open(single_gold_json_file_addr) as f:
            task = json.load(f)
        self.tasks_golds[task['task']] = task['golds']

    def _get_all_gold_ids(self, task_name):
        return set(sample['id'] for sample in self.tasks_golds[task_name])

    def _get_all_ids(self, samples):
        return set(sample['id'] for sample in samples)

    def evaluate_task(self, predicts_json_addr, task_name):
        with open(predicts_json_addr) as f:
            preds = json.load(f)
        if preds['task'] != task_name:
            raise AssertionError('The provided task_name and the results do not match.')
        if preds['task'] not in self.tasks_golds:
            raise AssertionError('The provided golds cannot be used to evaluate this task.')
        return self._evaluate_task(preds['golds'], task_name)

    def _evaluate_task(self, predictions, task_name):
        golds_dict = {y['id']: y['output'] for y in self.tasks_golds[task_name]}
        preds_dict = {x['id']: x['output'] for x in predictions}
        gold_ids = self._get_all_gold_ids(task_name)
        pred_ids = self._get_all_ids(predictions)
        if gold_ids != pred_ids:
            raise AssertionError(f'Predictions ids and gold ids do not match. Missing: {gold_ids - pred_ids}')

        if task_name == 'LaMP_2N':
            metric = create_metric_f1_accuracy([
                'food & drink', 'sports', 'education', 'parents', 'religion', 'travel',
                'business', 'crime', 'science & technology', 'culture & arts',
                'entertainment', 'politics', 'women', 'style & beauty', 'healthy living'
            ])
        elif task_name == 'LaMP_2M':
            metric = create_metric_f1_accuracy([
                'sci-fi', 'based on a book', 'comedy', 'action', 'twist ending', 'dystopia',
                'dark comedy', 'classic', 'psychology', 'fantasy', 'romance',
                'thought-provoking', 'social commentary', 'violence', 'true story'
            ])
        elif task_name == 'LaMP_4':
            metric = create_metric_rouge()
        else:
            raise ValueError(f'Unsupported task_name: {task_name}')

        gold_ids = list(gold_ids)
        golds = [golds_dict[idx] for idx in gold_ids]
        preds = [preds_dict[idx] for idx in gold_ids]
        return metric(preds, golds)
