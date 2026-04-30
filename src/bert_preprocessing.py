import torch
from transformers import BertTokenizer

def load_tokenizer(model_name='indobenchmark/indobert-base-p1'):
    return BertTokenizer.from_pretrained(model_name, do_lower_case=True)

# def encode_texts(texts, tokenizer, max_len=66):
#     input_ids = []
#     attention_masks = []

#     for text in texts:
#         encoded = tokenizer.encode_plus(
#             text,
#             add_special_tokens=True,
#             max_length=max_len,
#             padding='max_length',
#             truncation=True,
#             return_attention_mask=True,
#             return_tensors='pt'
#         )

#         input_ids.append(encoded['input_ids'].squeeze(0))
#         attention_masks.append(encoded['attention_mask'].squeeze(0))

#     input_ids = torch.stack(input_ids)
#     attention_masks = torch.stack(attention_masks)

#     return input_ids, attention_masks

def encode_texts(texts, tokenizer, max_len):
    input_ids = []
    attention_masks = []

    for text in texts:
        encoded = tokenizer(
            text,
            add_special_tokens=True,
            max_length=max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        input_ids.append(encoded["input_ids"])
        attention_masks.append(encoded["attention_mask"])

    input_ids = torch.cat(input_ids, dim=0)
    attention_masks = torch.cat(attention_masks, dim=0)

    return input_ids, attention_masks