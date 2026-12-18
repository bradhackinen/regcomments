import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,Dataset
from transformers import AutoTokenizer,RobertaModel,get_cosine_schedule_with_warmup

from regcomments.commenters.loaders import CommentStringData,OrgStringData,GoldCommentLabelData,GoldOrgLabelData

# Turn off toenizer parallelism (will use multiple workers instead, set with num_workers arg)
os.environ['TOKENIZERS_PARALLELISM'] = 'false'



class Classifier(nn.Module):
    def __init__(self,
                    labels,
                    model_class=RobertaModel,
                    model_name='roberta-base',
                    max_len=512,
                    device='cpu',
                    **unused_args):

        super().__init__()

        self.model_class = model_class
        self.model_name = model_name
        self.max_len = max_len
        self.labels = labels
        self.label_id_map = {label:i for i,label in enumerate(labels)}

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        try:
            self.transformer = model_class.from_pretrained(model_name)
        except OSError:
            self.transformer = model_class.from_pretrained(model_name,from_tf=True)

        self.linear_out = torch.nn.Linear(self.transformer.config.hidden_size,len(labels),bias=True)

        self.to(device)

    def to(self,device):
        super().to(device)
        self.device = device

    def forward(self,batch):

        transformer_out = self.transformer(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            return_dict=True)

        return transformer_out['pooler_output']

    def encode_string(self,string):
        if pd.isnull(string):
            string = ''

        # Encode string to create input and attention mask
        encoded = self.tokenizer.encode_plus(string,max_length=self.max_len,padding='max_length',truncation=True)
        input_ids = torch.tensor(encoded['input_ids']).long()
        attention_mask = torch.tensor(encoded['attention_mask'])

        return {'string':string,
                'input_ids':input_ids,
                'attention_mask':attention_mask,
                }

    def _init_training_loader(**args):
        pass

    def _init_input_loader(**args):
        pass


    def train_classifier(self,train_df,epochs=1,lr=2e-5,eps=1e-8,
                         weight_decay=0,batch_size=8,num_workers=1,
                         max_grad_norm=1,mixup=False,mixup_alpha=5,
                         progress_bar=True,grad_accumulation=1,
                         max_obs_per_class=None,
                         **unused_args):

        optimizer = torch.optim.AdamW(self.parameters(),lr=lr,eps=eps,weight_decay=weight_decay)

        n_steps = epochs*(len(train_df)//(batch_size*grad_accumulation) + 1)

        scheduler = get_cosine_schedule_with_warmup(optimizer,
                                                    num_warmup_steps=int(0.1*n_steps),
                                                    num_training_steps=n_steps
                                                    )

        self.history = []
        for epoch in range(epochs):
            if max_obs_per_class:
                epoch_train_df = (train_df
                                    .sample(frac=1)
                                    .groupby('label')
                                    .head(max_obs_per_class)
                                    .reset_index())
            else:
                epoch_train_df = train_df

            training_loader = self._init_training_loader(epoch_train_df,batch_size,num_workers)

            with tqdm(total=len(epoch_train_df),desc=f'Training epoch {epoch}',disable=not progress_bar) as pbar:
                
                a = 0
                optimizer.zero_grad()                
                for batch_number,batch in enumerate(training_loader):

                    h = {'epoch':epoch,'batch':batch_number,'train_loss':0,'n_obs':0}

                    batch = {k:v.to(self.device) for k,v in batch.items() if torch.is_tensor(v)}
                    n_batch = batch['label_id'].shape[0]

                    self.train()
                    X = self(batch)

                    if mixup:
                        mixup = int(mixup)

                        Y = F.one_hot(batch['label_id'],num_classes=len(self.labels)).float()


                        M = F.softmax(mixup_alpha*torch.rand((mixup,n_batch),device=self.device),dim=1)
                        
                        X = M@X
                        Y = M@Y

                        logits = self.linear_out(X)
                        loss = F.cross_entropy(logits,Y,reduction='mean')

                    else:
                        logits = self.linear_out(X)
                        loss = F.cross_entropy(logits,batch['label_id'],reduction='mean')
                    
                    loss /= grad_accumulation

                    loss.backward()
                    a += 1

                    if a >= grad_accumulation:

                        torch.nn.utils.clip_grad_norm_(self.parameters(),max_norm=max_grad_norm)

                        optimizer.step()
                        scheduler.step()
                        
                        optimizer.zero_grad()
                        a = 0

                    h['n_obs'] = n_batch
                    h['lr'] = scheduler.get_last_lr()[0]
                    h['loss'] = loss.detach().cpu().item()
                    
                    self.history.append(h)

                    pbar.update(n_batch)

        return pd.DataFrame(self.history)


    @torch.no_grad()
    def predict(self,input_obs,progress_bar=True,return_probs=True,batch_size=64,num_workers=1):

        with tqdm(total=len(input_obs),desc='Predicting',disable=not progress_bar) as pbar:
            input_loader = self._init_input_loader(input_obs,batch_size=batch_size,num_workers=num_workers)

            for batch in input_loader:

                batch_tensors = {k:v.to(self.device) for k,v in batch.items() if torch.is_tensor(v)}

                self.eval()
                X = self(batch_tensors)
                logits = self.linear_out(X)
                
                probs = F.softmax(logits,dim=1).to('cpu').numpy()
                
                predicted = [self.labels[i] for i in np.argmax(probs,axis=1)]

                for i in range(len(predicted)):

                    result = {k:v[i] for k,v in batch.items()}

                    result['predicted'] = predicted[i]

                    if return_probs:
                        for j,label in enumerate(self.labels):
                            result[f'prob_{label}'] = probs[i,j]

                    yield result

                pbar.update(len(predicted)) 


def score_predicted(predicted,gold,labels=None):
        
        predicted = np.array(predicted)
        gold = np.array(gold)
        
        if labels is None:
            labels = sorted(set(predicted) | set(gold))

        confusion_df = pd.DataFrame()
        for gold_label in labels:
            for predicted_label in labels:
                confusion_df.loc[gold_label,predicted_label] \
                    = ((gold==gold_label) & (predicted==predicted_label)).sum()

        class_scores = []
        for label in labels:
            tp = ((predicted == label) & (gold == label)).sum()
            fp = ((predicted == label) & (gold != label)).sum()
            tn = ((predicted != label) & (gold != label)).sum()
            fn = ((predicted != label) & (gold == label)).sum()

            tpr = tp/(tp + fn) if tp + fn else 0
            tnr = tn/(tn + fp) if tn + fp else 0
            ppv = tp/(tp + fp) if tp + fp else 0
            npv = tn/(tn + fn) if tn + fn else 0
            f1 = 2*ppv*tpr / (ppv + tpr) if ppv + tpr else 0

            class_scores.append({
                                'label':label,
                                'TP':tp,
                                'FP':fp,
                                'TN':tn,
                                'FN':fn,
                                'TPR':tpr,
                                'TNR':tnr,
                                'PPV':ppv,
                                'NPV':npv,
                                'F1':f1,
                                })
            
        class_scores_df = pd.DataFrame(class_scores)

        scores = {
            'confusion_matrix':confusion_df,
            'class_scores':class_scores_df,
            'macro_F1':class_scores_df['F1'].mean()
        }

        return scores


class CommentClassifier(Classifier):

    def _init_training_loader(self,train_df,batch_size,num_workers):
        return DataLoader(
                    GoldCommentLabelData(self,train_df),
                    batch_size=batch_size,
                    num_workers=num_workers,
                    drop_last=False,
                    shuffle=True
                    )

    def _init_input_loader(self,comment_ids,batch_size,num_workers):
        return DataLoader(
                    CommentStringData(self,comment_ids),
                    batch_size=batch_size,
                    drop_last=False,
                    num_workers=num_workers)
    
    def predict(self,comment_ids,**kwargs):
        for result in super().predict(comment_ids,**kwargs):
            result = {k:v for k,v in result.items() if k in ['comment_id','predicted']+['prob_'+label for label in self.labels]}
            yield result

    @torch.no_grad()
    def test_classifier(self,test_df):

        predicted_df = pd.DataFrame(list(self.predict(test_df['comment_id'])))

        assert len(predicted_df) == len(test_df)
        assert (predicted_df['comment_id'].values == test_df['comment_id'].values).all()

        scores = score_predicted(predicted_df['predicted'],test_df['label'])

        return predicted_df,scores


class OrgClassifier(Classifier):

    def _init_training_loader(self,train_df,batch_size,num_workers):
        return DataLoader(
                    GoldOrgLabelData(self,train_df),
                    batch_size=batch_size,
                    num_workers=num_workers,
                    drop_last=False,
                    shuffle=True
                    )
    
    def _init_input_loader(self,input_df,batch_size,num_workers):
        return DataLoader(
                    OrgStringData(self,input_df),
                    batch_size=batch_size,
                    drop_last=False,
                    num_workers=num_workers)
    
    def predict(self,input_df,**kwargs):
        for result in super().predict(input_df,**kwargs):
            result = {k:v for k,v in result.items() if k in ['comment_id','org_string','predicted']+['prob_'+label for label in self.labels]}
            yield result

    @torch.no_grad()
    def test_classifier(self,test_df):

        predicted_df = pd.DataFrame(list(self.predict(test_df)))

        assert len(predicted_df) == len(test_df)
        assert (predicted_df['comment_id'].values == test_df['comment_id'].values).all()
        assert (predicted_df['org_string'].values == test_df['org_string'].values).all()

        scores = score_predicted(predicted_df['predicted'],test_df['label'])

        return predicted_df,scores