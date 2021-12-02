import os
from argparse import ArgumentParser
# import argparse
from pathlib import Path
from copy import deepcopy
import pandas as pd
import re
from unidecode import unidecode
from tqdm import tqdm
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,Dataset
from transformers import AutoTokenizer,BertModel,CanineModel,RobertaModel
from regcomments import config

# Turn off toenizer parallelism (will use multiple workers instead, set with num_workers arg)
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def find_all(tensor,target):
    for i in range(0,1+tensor.size(0)-target.size(0)):
        if (tensor[i:i+target.size(0)] == target).min():
            yield i


def clean_text(s):
    # Empty strings may appear as NaNs. It's more convenient if they are strings.
    if pd.isnull(s):
        s = ''

    # Use unidecode to simplify unicode characters
    s = unidecode(s)

    # Simplify whitespace
    s = re.sub(r'\s+',' ',s)

    # Ensure we aren't tripped up by extra whitespace
    s = s.strip()

    return s


class StringData(Dataset):
    def __init__(self,strings,model):
        self.strings = strings
        self.model = model

    def __len__(self):
        return len(self.strings)

    def __getitem__(self,index):
        string = self.strings[index]
        obs = self.model.preprocess_string(string)
        obs['index'] = torch.tensor(index)
        return obs


class MatchData(Dataset):
    def __init__(self,string_matches,model,match_errors='ignore',tensors_only=False):

        if match_errors == 'warn':
            string_matches = [(s,m) for s,m in string_matches if len(model.preprocess_matches(s,m,print_warnings=True)['failed_groups']) == 0]

        elif match_errors in ['raise','drop']:
            n_unfiltered = len(string_matches)
            string_matches = [(s,m) for s,m in string_matches if len(model.preprocess_matches(s,m,print_warnings=True)['failed_groups']) == 0]
            n_dropped = n_unfiltered - len(string_matches)
            if n_dropped:
                if match_errors == 'raise':
                    raise ValueError(f'Found {n_dropped} observations where match groups could not be found in string')
                else:
                    print(f'Dropped {n_dropped} observations where match groups could not be found in string')

        elif match_errors != 'ignore':
            raise ValueError("Match errors must be one of {'warn','raise','drop','ignore'}")

        self.string_matches = string_matches
        self.model = model
        self.tensors_only = tensors_only

    def __len__(self):
        return len(self.string_matches)

    def __getitem__(self,index):
        source_string,match_string = self.string_matches[index]
        obs = self.model.preprocess_matches(source_string,match_string,print_warnings=False)
        obs['index'] = torch.tensor(index)

        if self.tensors_only:
            obs = {k:v for k,v in obs.items() if torch.is_tensor(v)}

        return obs


class OrgExtractor(nn.Module):
    def __init__(self,
                    model_class=RobertaModel,
                    model_name='roberta-large',
                    max_len=512,
                    train_batch_size=8,
                    extract_batch_size=64,
                    learning_rate=1e-4,
                    num_workers=0,
                    mark_newlines=False,
                    device='cpu',
                    use_amp=False,
                    **unused_args):

        super().__init__()

        self.model_class = model_class
        self.model_name = model_name
        self.max_len = max_len
        self.train_batch_size = train_batch_size
        self.extract_batch_size = extract_batch_size
        self.learning_rate = learning_rate
        self.num_workers = num_workers
        self.mark_newlines = mark_newlines
        self.use_amp = use_amp

        self.tokenizer = AutoTokenizer.from_pretrained(model_name,add_prefix_space=True)
        try:
            self.transformer = model_class.from_pretrained(model_name)
        except OSError:
            self.transformer = model_class.from_pretrained(model_name,from_tf=True)

        self.linear = torch.nn.Linear(self.transformer.config.hidden_size,2)

        self.to(device)

    def to(self,device):
        super().to(device)
        self.device = device

    def forward(self,batch):

        with torch.cuda.amp.autocast(enabled=self.use_amp):

            transformer_out = self.transformer(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                return_dict=True)

            h = transformer_out['last_hidden_state']

            logits = self.linear(h)

            span_logits,start_logits = logits[:,:,0],logits[:,:,1]

        return span_logits,start_logits

    def preprocess_string(self,string):

        # Clean and standardixe input text
        string = clean_text(string)

        if self.mark_newlines:
            # Newline characters in the string are informative about segmentation,
            # but are dropped by the tokenizer, so replace them with ";"
            string = re.sub(r'\n+',';',string)

        # Encode string to create input and attention mask
        encoded = self.tokenizer.encode_plus(string,max_length=self.max_len,padding=True,truncation=True)
        input_ids = torch.tensor(encoded['input_ids']).long()
        attention_mask = torch.tensor(encoded['attention_mask'])

        # # Raise errors if anything is not padded properly
        # assert len(input_ids) == self.max_len
        # assert len(attention_mask) == self.max_len
        #
        # # Raise errors if any vectors are "empty"
        # assert input_ids.max() > 0
        # assert attention_mask.max() > 0

        return {'processed':string,
                'input_ids':input_ids,
                'attention_mask':attention_mask,
                }

    def preprocess_matches(self,source_string,match_string,print_warnings=True):

        encoded = self.preprocess_string(source_string)
        input_ids = encoded['input_ids']
        attention_mask = encoded['attention_mask']

        # Build label vector from match substrings
        spans = torch.zeros_like(input_ids).float()
        starts = torch.zeros_like(input_ids).float()

        if match_string and not pd.isnull(match_string):

            grouped_matches = [sorted([clean_text(m) for m in group.split('\n') if m.strip()],key=len,reverse=True) for group in match_string.split('\n\n') if group.strip()]
            failed_matches = []
            failed_groups = []

            for match_group in grouped_matches:
                group_failed = True
                for match in match_group:
                    failed = True

                    encoded_match = self.tokenizer.encode_plus(match)

                    # Note: Trim off [CLS] and [SEP] tokens
                    target = torch.tensor(encoded_match['input_ids'][1:-1])

                    # print('input_ids',input_ids)
                    # print('target:',target)

                    for start in find_all(input_ids,target):
                        # Only start the match if it is not inside another match
                        # (sometimes an issue with orgs that have short and long versions of their name)
                        if not spans[start]:
                            # Add the match
                            end = start + len(target)
                            spans[start:end] = 1
                            starts[start] = 1

                            failed = False
                            group_failed = False

                    if failed:
                        failed_matches.append(match)
                if group_failed:
                    failed_groups.append(match_group)

            if failed_groups and print_warnings:
                print(f'\n\nWarning: {len(failed_groups)}/{len(grouped_matches)} groups could not be found in string:')
                print('-'*30)
                print(source_string)
                print('-'*30)
                print('Failed matches:')
                print('\t'+'\n\t'.join(failed_matches))
                print('-'*30)

        else:
            grouped_matches = []
            failed_matches = []
            failed_groups = []

        return {
                'input_ids':input_ids,
                'attention_mask':attention_mask,
                'spans':spans,
                'starts':starts,
                'source_string':source_string,
                'matches':grouped_matches,
                'failed_matches':failed_matches,
                'failed_groups':failed_groups,
                }

    def labels_to_match_pattern(self,spans,starts):
        pattern = ''.join('+' if starts[i] else ('-' if spans[i] else ' ') for i in range(1,len(spans)))
        return pattern

    def labels_to_match_locations(self,spans,starts):
        pattern = self.labels_to_match_pattern(spans,starts)
        for m in re.finditer(r'[\+\-]\-*',pattern):
            yield m.start(),m.end()

    def extract_labeled(self,string,spans,starts):
        tokens = self.tokenizer.tokenize(string)
        for start,end in self.labels_to_match_locations(spans,starts):
            parts = [t[2:] if t.startswith('##') else t for t in tokens[start:end]]
            for m in re.finditer(r'\s*'.join(re.escape(t) for t in parts),string):
                if m:
                    yield m.group(0)
                else:
                    print('\nWarning: Failed to find match substring')
                    print(string)
                    print(spans)

    def extract(self,strings,get_entropy=True):

        strings = list(strings)
        input_loader = DataLoader(StringData(strings,self),batch_size=self.extract_batch_size,drop_last=False,num_workers=self.num_workers)

        self.eval()
        with torch.no_grad():
            with tqdm(total=len(strings),desc='Extracting') as pbar:
                for batch in input_loader:

                    input_ids = batch['input_ids'].to(self.device)
                    mask = batch['attention_mask'].to(self.device)

                    spans_logits,starts_logits = self({'input_ids':input_ids,'attention_mask':mask})

                    spans_hat = ((spans_logits > 0)*mask).float()
                    starts_hat = ((starts_logits > 0)*mask).float()
                    if get_entropy:
                        spans_prob = 1/(1 + torch.exp(-spans_logits))
                        starts_prob = 1/(1 + torch.exp(-starts_logits))

                        entropies = 0.5*F.binary_cross_entropy_with_logits(spans_logits,spans_prob,weight=mask,reduction='none') \
                                  + 0.5*F.binary_cross_entropy_with_logits(starts_logits,starts_prob,weight=mask,reduction='none')

                        entropies = entropies.sum(1)

                    for i in range(mask.shape[0]):
                        string = strings[batch['index'][i]]
                        processed = batch['processed'][i]
                        extracted = list(self.extract_labeled(processed,spans_hat[i],starts_hat[i]))
                        if get_entropy:
                            yield {'source_string':string,'extracted':extracted,'entropy':float(entropies[i].detach().cpu())}
                        else:
                            yield {'source_string':string,'extracted':extracted}

                    pbar.update(input_ids.shape[0])

    def configure_optimizers(self):
        self.optimizer = torch.optim.AdamW(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=0,
                )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=1, verbose=True, factor=0.5)
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        return self.optimizer,self.scheduler,self.scaler

    def test_extractor(self,test_df,allow_close_matches=True,jaccard_threshold=0.9,match_errors='warn'):

        match_data = MatchData(test_df[['source_string','org_strings']].values,self,match_errors=match_errors)
        strings = [d['source_string'] for d in match_data]

        extracted_matches = self.extract(strings)

        results = []
        for obs,extracted in zip(match_data,extracted_matches):

            found_groups = set()
            true_matches = set()

            for x in extracted['extracted']:
                for i,group in enumerate(obs['matches']):
                    if x in group:
                        found_groups.add(i)
                        true_matches.add(x)

                    elif allow_close_matches:
                        for m in group:

                            x_bigrams = {x[j:j+2] for j in range(len(x)-1)}
                            m_bigrams = {m[j:j+2] for j in range(len(m)-1)}

                            if x_bigrams and m_bigrams:

                                jaccard = len(x_bigrams & m_bigrams) / len(x_bigrams | m_bigrams)

                                if jaccard > jaccard_threshold:

                                    found_groups.add(i)
                                    true_matches.add(x)
                                    break

            false_matches = set(extracted['extracted']) - true_matches
            missed_groups = set(range(len(obs['matches']))) - found_groups

            results.append({
                            'source_string':obs['source_string'],
                            'matches':obs['matches'],
                            'true_matches':sorted(true_matches),
                            'false_matches':sorted(false_matches),
                            'TP':len(found_groups),
                            'FN':len(missed_groups),
                            'FP':len(false_matches)
                            })

        results_df = pd.DataFrame(results)

        scores = {c:results_df[c].sum() for c in ['TP','FP','FN']}

        if scores['TP']:
            scores['precision'] = scores['TP'] / (scores['TP'] + scores['FP'])
            scores['recall'] = scores['TP'] / (scores['TP'] + scores['FN'])
            scores['F1'] = 2*(scores['precision']*scores['recall']) / (scores['precision'] + scores['recall'])

        else:
            scores['precision'] = 0
            scores['recall'] = 0
            scores['F1'] = 0

        return results_df,scores

    def train_extractor(self,train_df,validate_df,target='F1',max_epochs=10,early_stopping=True,early_stopping_patience=3,restore_best=True,match_errors='warn'):

        optimizer,scheduler,scaler = self.configure_optimizers()

        train_data = MatchData(train_df[['source_string','org_strings']].values,self,match_errors=match_errors,tensors_only=True)
        training_loader = DataLoader(train_data,batch_size=self.train_batch_size,num_workers=self.num_workers,drop_last=False,shuffle=True)

        self.train()
        self.history = []
        for epoch in range(max_epochs):

            h = {'epoch':epoch,'loss':0,'n_obs':0}

            with tqdm(total=len(train_data),desc=f'Training epoch {epoch}') as pbar:
                for batch in training_loader:

                    batch = {k:v.to(self.device) for k,v in batch.items() if torch.is_tensor(v)}

                    spans = batch['spans']
                    starts = batch['starts']
                    mask = batch['attention_mask']

                    span_logits,start_logits = self(batch)
                    loss = 0.5*F.binary_cross_entropy_with_logits(span_logits,spans,weight=mask,reduction='mean') \
                         + 0.5*F.binary_cross_entropy_with_logits(start_logits,starts,weight=mask,reduction='mean')

                    optimizer.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    # optimizer.step()

                    h['n_obs'] += spans.shape[0]
                    h['loss'] += loss.detach().cpu().item()

                    pbar.update(spans.shape[0])

            val_results_df,val_scores = self.test_extractor(validate_df,match_errors=match_errors)

            h.update(val_scores)

            print('Epoch loss:',h['loss'])
            print('Validation scores:')
            print('\t'+'\n\t'.join(f'{k}: {v}' for k,v in val_scores.items()))

            scheduler.step(h['loss'])

            self.history.append(h)

            # Save best version of the model according to validation score
            if restore_best:
                if val_scores[target] >= max(h[target] for h in self.history):
                    best_state = deepcopy({
                                    'state_dict':self.state_dict(),
                                    'epoch':epoch,
                                    'val_scores':val_scores
                                    })

            # Early stopping
            if early_stopping and (epoch - best_state['epoch'] > early_stopping_patience):
                print(f'Stopping training ({early_stopping_patience} epochs since best validation score)')
                break

        if restore_best:
            print(f"Restoring to best state (epoch {best_state['epoch']}):")
            for k,v in best_state['val_scores'].items():
                print(f'    {k}: {v:.4f}')

            self.load_state_dict(best_state['state_dict'])
            self.to(self.device)

        return pd.DataFrame(self.history)


def build_training_data(manual_df,seed=1,remove_acronyms=False,drop_duplicate_org_strings=False):
    """
    Use manually created org extraction data to create train/test/validate samples
    """

    manual_df = manual_df[['source_string','org_strings']].drop_duplicates()

    print(f'Found {len(manual_df)} unique training observations in manual_orgs.csv')

    if remove_acronyms:
        print('Removing acronyms')
        manual_df['org_strings'] = [re.sub(r'(?<=\S\n)[A-Z]+(\n|$)','',s) for s in manual_df['org_strings'].fillna('')]

    manual_df = manual_df.sample(frac=1,random_state=seed).reset_index()

    if drop_duplicate_org_strings:
        print('Dropping duplicate org_strings')
        manual_df = manual_df.drop_duplicates('org_strings')

    n_train = len(manual_df)//10
    n_validate = len(manual_df)//10

    test_df = manual_df.loc[0:n_train-1,:]
    validate_df = manual_df.loc[n_train:n_train+n_validate-1,:]
    train_df = manual_df.loc[n_train+n_validate:,:]

    print(f'Generated train/val/test data with {len(train_df)}/{len(validate_df)}/{len(test_df)} obs')

    return train_df,validate_df,test_df


if __name__ == "__main__":

    parser = ArgumentParser()

    parser.add_argument('--manual_orgs_file',type=str,default=str(Path(config.project_dir)/'org_extraction'/'training_data'/'manual_orgs.csv'))
    parser.add_argument('--n_test',type=int,default=10)
    parser.add_argument('--max_epochs',type=int,default=20)
    parser.add_argument('--drop_dup_orgs',action='store_true',dest='drop_dup_orgs')
    parser.add_argument('--remove_acronyms',action='store_true',dest='remove_acronyms')
    parser.add_argument('--training_match_errors',type=str,default='warn')
    parser.add_argument('--amp',action='store_true',dest='amp')
    parser.add_argument('--train_batch_size',type=int,default=8)
    parser.add_argument('--extract_batch_size',type=int,default=64)
    parser.add_argument('--device',type=str,default=config.org_extractor_args.get('device','cpu'))

    args = parser.parse_args()

    manual_df = pd.read_csv(args.manual_orgs_file)

    results = []
    for i in range(args.n_test):

        train_df,validate_df,test_df = build_training_data(manual_df,seed=i,remove_acronyms=args.remove_acronyms,drop_duplicate_org_strings=args.drop_dup_orgs)

        extractor = OrgExtractor(use_amp=args.amp,train_batch_size=args.train_batch_size,extract_batch_size=args.extract_batch_size)
        # extractor.to(args.device)
        extractor.train_extractor(train_df,validate_df,max_epochs=args.max_epochs,match_errors=args.training_match_errors)

        test_results_df,test_scores = extractor.test_extractor(test_df)

        print('\nTest scores:')
        print('\t'+'\n\t'.join(f'{k}: {v}' for k,v in test_scores.items()))

        test_results_df.to_csv(Path(config.project_dir)/'org_extraction'/'review'/'test_results.csv',index=False)

        results.append(test_scores)

        results_df = pd.DataFrame(results)

        print(f'\nDistribution of test results with {i+1} samples')
        print(results_df.describe())




    # train_file = Path(config.data_dir)/'org_extraction'/'train.csv'
    # validate_file = Path(config.data_dir)/'org_extraction'/'validate.csv'
    # test_file = Path(config.data_dir)/'org_extraction'/'test.csv'
