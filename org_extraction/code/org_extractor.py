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
from transformers import AutoTokenizer,BertModel
from regcomments import config

# Turn off toenizer parallelism (will use multiple workers instead, set with num_workers arg)
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def find_all(tensor,target):
    for i in range(0,1+tensor.size(0)-target.size(0)):
        candidate = tensor[i:i+target.size(0)]
        if (target == candidate).min():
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
    def __init__(self,string_matches,model,print_warnings=True,tensors_only=False):

        self.string_matches = string_matches
        self.model = model
        self.tensors_only = tensors_only
        self.print_warnings = print_warnings

    def __len__(self):
        return len(self.string_matches)

    def __getitem__(self,index):
        source_string,match_string = self.string_matches[index]
        obs = self.model.preprocess_matches(source_string,match_string,print_warnings=self.print_warnings)
        obs['index'] = torch.tensor(index)

        if self.tensors_only:
            obs = {k:v for k,v in obs.items() if torch.is_tensor(v)}

        return obs


class OrgExtractor(nn.Module):
    def __init__(self,
                    model_class=BertModel,
                    model_name='bert-base-cased',
                    max_len=512,
                    train_batch_size=8,
                    extract_batch_size=64,
                    learning_rate=1e-5,
                    num_workers=0,
                    newline_marker='[SEP]',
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
        self.newline_marker = newline_marker
        self.use_amp = use_amp

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        try:
            self.transformer = model_class.from_pretrained(model_name)
        except OSError:
            self.transformer = model_class.from_pretrained(model_name,from_tf=True)

        self.linear_in = torch.nn.Linear(self.transformer.config.hidden_size,self.transformer.config.hidden_size)
        # self.linear_lead = torch.nn.Linear(self.transformer.config.hidden_size,self.transformer.config.hidden_size)
        # self.linear_lag = torch.nn.Linear(self.transformer.config.hidden_size,self.transformer.config.hidden_size)
        self.linear_out = torch.nn.Linear(self.transformer.config.hidden_size,2)
        self.relu = torch.nn.ReLU()
        self.dropout = torch.nn.Dropout()

        self.newline_id = self.tokenizer.encode_plus(self.newline_marker)['input_ids'][1]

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

            h = self.relu(self.linear_in(h))

            h = self.dropout(h)
            #
            # h[:,:-1,:] += self.relu(self.linear_lead(h[:,1:,:]))
            # h[:,1:,:] += self.relu(self.linear_lag(h[:,:-1,:]))

            logits = self.linear_out(h)

            span_logits,start_logits = logits[:,:,0],logits[:,:,1]

        return span_logits,start_logits

    def preprocess_string(self,string):
        if pd.isnull(string):
            string = ''

        string = string.replace('\n',' '+self.newline_marker+' ')

        # Clean and standardixe input text
        string = clean_text(string)

        # Encode string to create input and attention mask
        encoded = self.tokenizer.encode_plus(string,max_length=self.max_len,padding='max_length',truncation=True)
        input_ids = torch.tensor(encoded['input_ids']).long()
        attention_mask = torch.tensor(encoded['attention_mask'])

        # Raise errors if anything is not padded properly
        assert len(input_ids) == self.max_len
        assert len(attention_mask) == self.max_len

        # Raise errors if any vectors are "empty"
        assert input_ids.max() > 0
        assert attention_mask.max() > 0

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

        match_groups = []

        if match_string and not pd.isnull(match_string):

            group_strings = [s for s in match_string.split('\n\n') if s.strip()]

            for group_string in group_strings:

                gold_matches = [clean_text(m) for m in group_string.split('\n') if m.strip()]
                gold_matches.sort(key=len,reverse=True)

                feasible = []
                failed = []

                for gold_match in gold_matches:

                    encoded_match = self.tokenizer.encode_plus(gold_match)

                    # Note: Trim off [CLS] and [SEP] tokens
                    target = torch.tensor(encoded_match['input_ids'][1:-1])

                    # Find newline chars
                    newline_locs = input_ids == self.newline_id

                    # Create search data without newlines and store where tokens were originally located
                    search_ids = input_ids[~newline_locs]
                    search_locs = torch.arange(len(input_ids))[~newline_locs]

                    match_starts = list(find_all(search_ids,target))

                    if len(match_starts):

                        for start in match_starts:

                            # Convert back to input_id locations
                            start = search_locs[start]

                            # Only start the match if it is not inside another match
                            # (sometimes an issue with orgs that have short and long versions of their name)
                            # Otherwise count it as overlapped
                            if not spans[start]:
                                # Add the match to the spans and starts tensors
                                end = start + len(target)
                                spans[start:end] = 1
                                starts[start] = 1

                        feasible.append(gold_match)

                    else:
                        failed.append(gold_match)

                match_groups.append({
                                'gold':gold_matches,
                                'feasible':feasible,
                                'failed':failed,
                                })

            if print_warnings:
                failed_groups = [g for g in match_groups if not g['feasible']]
                # failed_matches = [m for g in match_groups for m in g['failed']]
                # any_failed = any(g['failed'] for g in match_groups)

                if failed_groups:
                    print(f'\n\nWarning: {len(failed_groups)}/{len(match_groups)} match groups could not be found in string:')
                    print('-'*30)
                    print(source_string)
                    print('-'*30)
                    # print('Failed matches:')
                    # print('\t'+'\n\t'.join(failed_matches))
                    # print('-'*30)
                    print(match_groups)

        return {
                'input_ids':input_ids,
                'attention_mask':attention_mask,
                'spans':spans,
                'starts':starts,
                'source_string':source_string,
                'match_groups':match_groups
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
                    s = m.group(0)
                    s = s.replace(self.newline_marker,' ')
                    s = re.sub(r'\s+',' ',s)
                    s = s.strip()
                    yield s
                else:
                    print('\nWarning: Failed to find match substring')
                    print(string)
                    print(spans)

    def extract(self,strings,get_entropy=True,filter_pattern=r'[A-Z]{2,}|[A-Za-z]{3,}'):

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

                    for i in range(input_ids.shape[0]):
                        string = strings[batch['index'][i]]
                        processed = batch['processed'][i]
                        extracted = list(self.extract_labeled(processed,spans_hat[i],starts_hat[i]))

                        if filter_pattern:
                            extracted = [s for s in extracted if re.search(filter_pattern,s)]

                        if get_entropy:
                            yield {'source_string':string,'extracted':extracted,'entropy':float(entropies[i].detach().cpu())}
                        else:
                            yield {'source_string':string,'extracted':extracted}

                        pbar.update()

    def configure_optimizers(self):
        self.optimizer = torch.optim.AdamW(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=0,
                )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=1, verbose=True, factor=0.5)
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        return self.optimizer,self.scheduler,self.scaler

    def test_extractor(self,test_df,jaccard_threshold=0.9,print_match_warnings=True):

        match_data = MatchData(test_df[['source_string','org_strings']].values,self,print_warnings=print_match_warnings)
        strings = [d['source_string'] for d in match_data]

        extracted_matches = self.extract(strings)

        group_results = []
        for i,(obs,extracted) in enumerate(zip(match_data,extracted_matches)):

            for group in obs['match_groups']:

                found = set()

                for x in extracted['extracted']:

                    if x in group['gold']:
                        found.add(x)

                    elif 0 < jaccard_threshold < 1:
                        for m in group['gold']:

                            x_bigrams = {x[j:j+2] for j in range(len(x)-1)}
                            m_bigrams = {m[j:j+2] for j in range(len(m)-1)}

                            if x_bigrams and m_bigrams:

                                jaccard = len(x_bigrams & m_bigrams) / len(x_bigrams | m_bigrams)

                                if jaccard > jaccard_threshold:

                                    found.add(x)
                                    break

                group_results.append({
                                'obs':i,
                                'source_string':obs['source_string'],
                                'gold':group['gold'],
                                'feasible':group['feasible'],
                                'failed':group['failed'],
                                'found':found,
                                # 'false':sorted(set(extracted['extracted']) - found),
                                })

        results_df = pd.DataFrame(group_results)

        results_df['all_gold'] = results_df.groupby('obs')['gold'].transform('sum').apply(set)
        results_df['false'] = [found - all_gold for found,all_gold in results_df[['found','all_gold']].values]

        scores_df = results_df.copy()
        for c in ['found','feasible','failed','false']:
            scores_df[c] = scores_df[c].apply(len)

        scores_df = scores_df.assign(
                    TP = scores_df['found'] > 0,
                    FP = scores_df['false'],
                    gold_FN = scores_df['found'] == 0,
                    feasible_FN = (scores_df['feasible'] > 0) & (scores_df['found'] == 0)
                    )

        scores = {c:scores_df[c].sum() for c in ['TP','FP','gold_FN','feasible_FN']}

        if scores['TP']:
            for k in ['gold','feasible']:
                scores[f'{k}_precision'] = scores['TP'] / (scores['TP'] + scores['FP'])
                scores[f'{k}_recall'] = scores['TP'] / (scores['TP'] + scores[f'{k}_FN'])
                scores[f'{k}_F1'] = 2*(scores[f'{k}_precision']*scores[f'{k}_recall']) / (scores[f'{k}_precision'] + scores[f'{k}_recall'])

        else:
            for k in ['gold','feasible']:
                scores[f'{k}_precision'] = 0
                scores[f'{k}_recall'] = 0
                scores[f'{k}_F1'] = 0

        for k in ['gold','feasible']:
            scores[f'{k}_correct'] = (scores_df.groupby('obs')[['FP',f'{k}_FN']].sum().max(axis=1) == 0).mean()

        return results_df,scores

    def train_extractor(self,train_df,validate_df,target='feasible_F1',
                        max_epochs=10,early_stopping=True,early_stopping_patience=3,
                        restore_best=True,print_match_warnings=True):

        optimizer,scheduler,scaler = self.configure_optimizers()

        train_data = MatchData(train_df[['source_string','org_strings']].values,self,print_warnings=print_match_warnings,tensors_only=True)
        training_loader = DataLoader(train_data,batch_size=self.train_batch_size,num_workers=self.num_workers,drop_last=False,shuffle=True)

        self.history = []
        for epoch in range(max_epochs):

            h = {'epoch':epoch,'loss':0,'n_obs':0}

            with tqdm(total=len(train_data),desc=f'Training epoch {epoch}') as pbar:
                for batch in training_loader:

                    batch = {k:v.to(self.device) for k,v in batch.items() if torch.is_tensor(v)}

                    spans = batch['spans']
                    starts = batch['starts']
                    mask = batch['attention_mask']

                    self.train()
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

            val_results_df,val_scores = self.test_extractor(validate_df,print_match_warnings=print_match_warnings)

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


# if __name__ == "__main__":
#
#     parser = ArgumentParser()
#
#     parser.add_argument('--manual_orgs_file',type=str,default=str(Path(config.project_dir)/'org_extraction'/'training_data'/'manual_orgs.csv'))
#     parser.add_argument('--n_test',type=int,default=10)
#     parser.add_argument('--max_epochs',type=int,default=20)
#     parser.add_argument('--drop_dup_orgs',action='store_true',dest='drop_dup_orgs')
#     parser.add_argument('--remove_acronyms',action='store_true',dest='remove_acronyms')
#     parser.add_argument('--print_match_warnings',action='store_true',dest='print_match_warnings')
#     parser.add_argument('--amp',action='store_true',dest='amp')
#     parser.add_argument('--train_batch_size',type=int,default=8)
#     parser.add_argument('--extract_batch_size',type=int,default=64)
#     parser.add_argument('--device',type=str,default=config.org_extractor_args.get('device','cpu'))
#
#     args = parser.parse_args()
#
#     manual_df = pd.read_csv(args.manual_orgs_file)
#
#     results = []
#     for i in range(args.n_test):
#
#         train_df,validate_df,test_df = build_training_data(manual_df,seed=i,remove_acronyms=args.remove_acronyms,drop_duplicate_org_strings=args.drop_dup_orgs)
#
#         extractor = OrgExtractor(use_amp=args.amp,train_batch_size=args.train_batch_size,extract_batch_size=args.extract_batch_size)
#         # extractor.to(args.device)
#         extractor.train_extractor(train_df,validate_df,max_epochs=args.max_epochs,print_match_warnings=args.print_match_warnings)
#
#         test_results_df,test_scores = extractor.test_extractor(test_df)
#
#         print('\nTest scores:')
#         print('\t'+'\n\t'.join(f'{k}: {v}' for k,v in test_scores.items()))
#
#         test_results_df.to_csv(Path(config.project_dir)/'org_extraction'/'review'/'test_results.csv',index=False)
#
#         results.append(test_scores)
#
#         results_df = pd.DataFrame(results)
#
#         print(f'\nDistribution of test results with {i+1} samples')
#         print(results_df.describe())




    # train_file = Path(config.data_dir)/'org_extraction'/'train.csv'
    # validate_file = Path(config.data_dir)/'org_extraction'/'validate.csv'
    # test_file = Path(config.data_dir)/'org_extraction'/'test.csv'

#
# extractor = OrgExtractor()
#
# source_string = '''
# TITLE:
# Comment Submitted by Alan R. Klestadt, National Customs Brokers & Forwarders Association of America, Inc.
# BODY 1:
# The National Customs Brokers and Forwarders Association of America ("NCBFAA") submits these comments in response to the Notice of Proposed Rulemaking ("NPRM") involving the "Establishment of Due Process Procedures on License-Like Processes." The NPRM seeks to establish procedures for suspending or revoking an assigned entry filer code and for discontinuing immediate delivery and remote location filing privileges. While immediate delivery and remote location filing are privileges which facilitate...
# CLOSING:
# Sincerely,
# NATIONAL CUSTOMS BROKERS &
# FORWARDERS ASSOCIATION OF AMERICA
# Alan R. Klestadt
# Customs Counsel
# SERVICE  •  INTEGRITY  •  TRUST
# INTERNET: www.ncbfaa.org
# E-MAIL: staff@ncbfaa.org
# '''
#
# org_strings = '''NATIONAL CUSTOMS BROKERS & FORWARDERS ASSOCIATION OF AMERICA
# National Customs Brokers & Forwarders Association of America, Inc.
# National Customs Brokers and Forwarders Association of America
# NATIONAL CUSTOMS BROKERS & FORWARDERS ASSOCIATION OF AMERICA'''
#
#
# extractor.preprocess_matches(source_string,org_strings,print_warnings=True)


# extractor.newline_id
