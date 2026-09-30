from datasets import load_dataset
from transformers import BertForQuestionAnswering, BertTokenizerFast

load_dataset("rajpurkar/squad", split="train")
BertTokenizerFast.from_pretrained("bert-base-uncased")
BertForQuestionAnswering.from_pretrained("bert-base-uncased")
print("Cache ready.")
