from datasets import load_dataset

dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")

print(dataset)
print(dataset["train"][0])