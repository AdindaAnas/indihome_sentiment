import torch.nn as nn
from transformers import BertModel

class BertClassifier(nn.Module):
    def __init__(self, n_classes=2, dropout_rate=0.3):
        super(BertClassifier, self).__init__()
        self.bert = BertModel.from_pretrained('indobenchmark/indobert-base-p1')
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(768, n_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            # return_dict=True
        )
        
        # pooled_output = outputs.pooler_output
        pooled_output = outputs[1]
        pooled_output = self.dropout(pooled_output)
        return self.classifier(pooled_output)