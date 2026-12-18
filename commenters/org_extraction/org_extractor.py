import os
from copy import deepcopy
import pandas as pd
import re
from tqdm import tqdm
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer,RobertaModel,get_cosine_schedule_with_warmup

from regcomments.commenters.loaders import CommentStringData,GoldCommentOrgsData

# Turn off toenizer parallelism (will use multiple workers instead, set with num_workers arg)
os.environ['TOKENIZERS_PARALLELISM'] = 'false'



class OrgExtractor(nn.Module):
    def __init__(self,
                    model_class=RobertaModel,
                    model_name='roberta-base',
                    max_len=512,
                    
                    num_workers=0,
                    device='cpu',
                    **unused_args):

        super().__init__()

        self.model_class = model_class
        self.model_name = model_name
        self.max_len = max_len
        self.num_workers = num_workers

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        try:
            self.transformer = model_class.from_pretrained(model_name)
        except OSError:
            self.transformer = model_class.from_pretrained(model_name,from_tf=True)

        self.linear_out = torch.nn.Linear(self.transformer.config.hidden_size,2)

        self.to(device)

    def to(self,device):
        super().to(device)
        self.device = device

    def forward(self,batch):

        transformer_out = self.transformer(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            return_dict=True)

        h = transformer_out['last_hidden_state']

        logits = self.linear_out(h)

        span_logits,start_logits = logits[:,:,0],logits[:,:,1]

        return span_logits,start_logits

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

    def encode_matches(self,comment_string,match_string,print_warnings=True):

        encoded = self.encode_string(comment_string)
        input_ids = encoded['input_ids']

        tokens = [self.tokenizer.decode(t) for t in input_ids[1:-1]]
        token_lens = torch.tensor([len(t) for t in tokens])
        token_ends = token_lens.cumsum(0)

        # Build label vector from match substrings
        spans = torch.zeros_like(input_ids).long()
        starts = torch.zeros_like(input_ids).long()

        match_groups = []
        if match_string and not pd.isnull(match_string) and len(tokens):

            # Process match groups
            group_strings = [s for s in match_string.split('\n\n') if s.strip()]
            for group_string in group_strings:
                gold_matches = [m for m in group_string.split('\n') if m.strip()]

                # Add longest matches first
                # (Sometimes a short version of a name is a subset of a longer version)
                gold_matches.sort(key=len,reverse=True)

                # Update spans and starts while tracking which matches failed
                feasible = []
                failed = []
                for gold_match in gold_matches:
                    match_pattern = r'\s+'.join([re.escape(s) for s in gold_match.split()])
                    match_locs = list(re.finditer(match_pattern,comment_string))
                    is_feasible = False

                    for m in match_locs:
                        if m.end() <= token_ends[-1]:
                            is_feasible = True
                        else:
                            # Skip matches that occur in tokens truncated by max input length
                            continue

                        start_loc = torch.nonzero(token_ends > m.start())[0][0]+1
                        end_loc = torch.nonzero(token_ends >= m.end())[0][0]+2

                        # Only add the match to the labels if it isn't inside a longer match
                        if not spans[start_loc]:
                            spans[start_loc:end_loc] = 1
                            starts[start_loc] = 1

                    if is_feasible:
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
                    print(comment_string)
                    print('-'*30)
                    # print('Failed matches:')
                    # print('\t'+'\n\t'.join(failed_matches))
                    # print('-'*30)
                    print(match_groups)

        encoded['spans'] = spans.float()
        encoded['starts'] = starts.float()
        encoded['match_groups'] = match_groups

        return encoded

    def decode_matches(self,input_ids,spans,starts,segment_re=r'\+\-*( \-+)*'):

        # Convert the binary labels into a string pattern
        match_pattern = ''.join('+' if (starts[i] and spans[i]) else ('-' if spans[i] else ' ')
                                    for i in range(1,len(spans)))

        # Use re to find individual match segments
        decoded = []
        for m in re.finditer(segment_re,match_pattern):
            # Extract the raw match string
            s = self.tokenizer.decode(input_ids[m.start()+1:m.end()+1])

            # Standardize whitespace
            s = re.sub(r'\s+',' ',s.strip())

            decoded.append({'string':s,'start':m.start()+1,'end':m.end()+1})

        return decoded

    @torch.no_grad()
    def extract(self,comment_ids,threshold=0.5,batch_size=64,max_local_entropy=1,local_entropy_bw=2,
                    min_chars=2,strip=True,progress_bar=True):

        self.to(self.device)

        input_loader = DataLoader(CommentStringData(self,comment_ids),batch_size=batch_size,drop_last=False,num_workers=self.num_workers)

        self.eval()
        with tqdm(total=len(comment_ids),desc='Extracting',disable=not progress_bar,smoothing=0) as pbar:
            for batch in input_loader:

                input_ids = batch['input_ids'].to(self.device)
                mask = batch['attention_mask'].to(self.device)

                spans_logits,starts_logits = self({'input_ids':input_ids,'attention_mask':mask})

                spans_prob = torch.special.expit(spans_logits)*mask
                starts_prob = torch.special.expit(starts_logits)*mask

                spans_pred = (spans_prob > threshold)
                starts_pred = (starts_prob > threshold)

                entropies = 0.5*F.binary_cross_entropy_with_logits(spans_logits,spans_prob,weight=mask,reduction='none') \
                            + 0.5*F.binary_cross_entropy_with_logits(starts_logits,starts_prob,weight=mask,reduction='none')

                for i in range(input_ids.shape[0]):
                    # print(i)
                    extracted = []
                    for decoded in self.decode_matches(input_ids[i],spans_pred[i],starts_pred[i]):
                        s = decoded['string']

                        if strip:
                            s = s.strip()

                        if len(s) < min_chars:
                            continue

                        local_entropy = entropies[i][max(0,decoded['start']-local_entropy_bw):decoded['end']+local_entropy_bw].mean().item()

                        if local_entropy > max_local_entropy:
                            continue

                        extracted.append({
                                            'string':s,
                                            'local_entropy':local_entropy
                                            })

                    result = {
                        'comment_id':batch['comment_id'][i],
                        'comment_string':batch['comment_string'][i],
                        'extracted':extracted,
                        'total_entropy':entropies[i].sum().item()
                        }

                    pbar.update()

                    yield result

                pbar.refresh()

    @torch.no_grad()
    def test_extractor(self,test_df,similarity_model,threshold=0.5,similarity_threshold=0.8,print_match_warnings=False,**kwargs):

        results = []
        for match_data in tqdm(GoldCommentOrgsData(self,test_df,print_warnings=print_match_warnings),
                                desc='Scoring test data'):

            TP_strings = []
            FP_strings = []
            TP_groups = []
            FN_groups = []

            extracted = next(self.extract([match_data['comment_id']],
                                            progress_bar=False,
                                            threshold=threshold,
                                            **kwargs))

            pred_strings = sorted({d['string'] for d in extracted['extracted']})

            # Case 1: There are both gold and extracted org strings
            if match_data['match_groups'] and pred_strings:

                match_df = pd.DataFrame([(i,s) for i,g in enumerate(match_data['match_groups'])
                                                for s in g['gold']],
                                            columns=['group','org_string'])

                gold_V = similarity_model.embed(match_df['org_string']).V
                pred_V = similarity_model.embed(pred_strings).V

                sim_scores = similarity_model.score_model(gold_V@pred_V.T)

                match_df = match_df.set_index(['group','org_string'])
                for i,s in enumerate(pred_strings):
                    match_df[s] = sim_scores[:,i]
                    match_df = match_df.copy()

                # Take highest scoring match for each group
                match_df = match_df.groupby(level=0).max()

                # Identify True Positives, etc
                TP_strings = list(match_df.columns[match_df.max().T >= threshold])
                FP_strings = list(match_df.columns[match_df.max().T < threshold])
                TP_groups = list(match_df.index[match_df.T.max() >= threshold])
                FN_groups = list(match_df.index[match_df.T.max() < threshold])

            # Case 2: There are gold org_strings, but nothing extracted
            elif match_data['match_groups']:
                FN_groups = list(range(len(match_data['match_groups'])))

            # Case 3: There are no gold strings, but something was extracted anyway
            elif pred_strings:
                FP_strings = pred_strings

            # Identify gold and feasible FN strings
            # grouped_gold_strings = [g['feasible'] for g in match_data['match_groups'] if g]
            gold_FN_strings = [s for i in FN_groups for s in match_data['match_groups'][i]['gold']]

            feasible = {s for g in match_data['match_groups'] for s in g['feasible']}
            feasible_FN_strings = [s for s in gold_FN_strings if s in feasible]

            # Store the results
            result = {
                        'comment_id':match_data['comment_id'],
                        'comment_string':match_data['comment_string'],
                        'gold_strings':[g['gold'] for g in match_data['match_groups'] if g],
                        'failed_strings':[g['failed'] for g in match_data['match_groups'] if g],
                        'total_entropy':extracted['total_entropy'],
                        'TP_strings':TP_strings,
                        'FP_strings':FP_strings,
                        'gold_FN_strings':gold_FN_strings,
                        'feasible_FN_strings':feasible_FN_strings,
                        }

            # Compute group-level confusion matrix entries
            result['TP'] = len(TP_groups)

            if FP_strings:
                # Group the False Positive strings and count the groups
                result['FP'] = len(similarity_model.embed(FP_strings).unite_similar(threshold=similarity_threshold).groups)
            else:
                result['FP'] = 0

            result['gold_FN'] = len(FN_groups)
            result['feasible_FN'] = sum(bool(match_data['match_groups'][i]['feasible']) for i in FN_groups)

            results.append(result)

        # Build results dataframe
        results_df = pd.DataFrame(results)

        # Compute confusion scores
        scores = {c:results_df[c].sum() for c in ['TP','FP','gold_FN','feasible_FN']}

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
            scores[f'{k}_correct'] = (results_df[['FP',f'{k}_FN']].max(axis=1) == 0).mean()

        return results_df,scores

    def train_extractor(self,train_df,max_epochs=1,warmup_frac=0.1,
                        batch_size=1,lr=1e-5,eps=1e-8,weight_decay=0,
                        print_match_warnings=False):

        optimizer = torch.optim.AdamW(self.parameters(),lr=lr,eps=eps,weight_decay=weight_decay)

        num_training_steps = max_epochs*len(train_df)//batch_size
        num_warmup_steps = int(warmup_frac*num_training_steps)

        scheduler = get_cosine_schedule_with_warmup(optimizer,
                                                    num_warmup_steps=num_warmup_steps,
                                                    num_training_steps=num_training_steps)

        train_data = GoldCommentOrgsData(self,train_df,print_warnings=print_match_warnings,tensors_only=True)
        training_loader = DataLoader(train_data,batch_size=batch_size,num_workers=self.num_workers,drop_last=False,shuffle=True)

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

                    optimizer.zero_grad()

                    span_logits,start_logits = self(batch)
                    loss = 0.5*F.binary_cross_entropy_with_logits(span_logits,spans,weight=mask,reduction='mean') \
                            + 0.5*F.binary_cross_entropy_with_logits(start_logits,starts,weight=mask,reduction='mean')

                    loss.backward()
                    optimizer.step()
                    scheduler.step()

                    h['n_obs'] += spans.shape[0]
                    h['loss'] += loss.detach().cpu().item()

                    pbar.update(spans.shape[0])

            self.history.append(h)


        return pd.DataFrame(self.history)


def build_training_data(manual_df,seed=1,remove_acronyms=False,drop_duplicate_org_strings=False):
    """
    Use manually created org extraction data to create train/test/validate samples
    """

    manual_df = manual_df[['comment_id','org_strings']].drop_duplicates()

    print(f'Found {len(manual_df)} unique training observations in manual_orgs.csv')

    if remove_acronyms:
        print('Removing acronyms')
        manual_df['org_strings'] = [re.sub(r'(?<=\S\n)[A-Z]+(\n|$)','',s) for s in manual_df['org_strings'].fillna('')]

    manual_df = manual_df.sample(frac=1,random_state=seed).reset_index()

    if drop_duplicate_org_strings:
        print('Dropping duplicate org_strings')
        manual_df = manual_df.drop_duplicates('org_strings')

    n_test = len(manual_df)//10
    n_validate = len(manual_df)//10

    test_df = manual_df.loc[0:n_test-1,:]
    validate_df = manual_df.loc[n_test:n_test+n_validate-1,:]
    train_df = manual_df.loc[n_test+n_validate:,:]

    print(f'Generated train/val/test data with {len(train_df)}/{len(validate_df)}/{len(test_df)} obs')

    return train_df,validate_df,test_df
