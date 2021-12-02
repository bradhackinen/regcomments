import os
from argparse import ArgumentParser
from pathlib import Path
from collections import OrderedDict
import pandas as pd
import re
from unidecode import unidecode
from tqdm import tqdm
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Dataset
import pytorch_lightning
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from transformers import AutoTokenizer,BertModel
# from regDotGov.config import data_dir


# Turn off toenizer parallelism (will use multiple workers instead, set with num_workers arg)
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def findAll(tensor,target):
    for i in range(0,1+tensor.size(0)-target.size(0)):
        if (tensor[i:i+target.size(0)] == target).min():
            yield i


def cleanText(s):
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


class InputData(Dataset):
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


class OrgExtractor(pytorch_lightning.LightningModule):

    @staticmethod
    def add_extractor_args(parent_parser):
        parser = ArgumentParser(parents=[parent_parser],add_help=False)

        parser.add_argument('--bert_model',type=str)
        parser.add_argument('--max_len',type=int),
        parser.add_argument('--batch_size',type=int),
        parser.add_argument('--learning_rate',type=float),
        parser.add_argument('--num_workers',type=int),
        parser.add_argument('--mark_newlines',type=str)
        parser.add_argument('--train_file',type=str)
        parser.add_argument('--validation_file',type=str)
        parser.add_argument('--test_file',type=str)
        # parser.add_argument('--extraction_device',type=str)
        parser.add_argument('--append_string_source',type=bool)

        return parser

    def __init__(self,
                    bert_model='bert-base-multilingual-cased',
                    max_len=128,
                    batch_size=32,
                    learning_rate=1e-5,
                    num_workers=0,
                    mark_newlines=False,
                    train_file=None,
                    validation_file=None,
                    test_file=None,
                    # extraction_device = 'cpu',
                    append_string_source=False,
                    **unused_args):

        super(OrgExtractor, self).__init__()
        #
        # if isinstance(args,list):
        #     parser = ArgumentParser()
        #     parser = OrgExtractor.add_extractor_args(parser)
        #     args = parser.parse_args([str(a) for a in args])

        # Save args as hyperparemeters and store them in self.hparams
        self.save_hyperparameters()

        # If model is being trained, load training files
        if self.hparams.train_file:
            self.train_file = Path(self.hparams.train_file)
            self.val_file = Path(self.hparams.validation_file)

        if self.hparams.test_file:
            self.test_file = Path(self.hparams.test_file)

        self.tokenizer = AutoTokenizer.from_pretrained(self.hparams.bert_model)
        self.transformer = BertModel.from_pretrained(self.hparams.bert_model)
        self.linear = torch.nn.Linear(self.transformer.config.hidden_size,2)
        self.dropout = torch.nn.Dropout(0.5)

        self.results = []

    def forward(self,batch):
        bert_out = self.transformer(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            return_dict=True)

        h = bert_out['last_hidden_state']

        h = self.dropout(h)

        logits = self.linear(h)

        span_logits,start_logits = logits[:,:,0],logits[:,:,1]

        return span_logits,start_logits

    def preprocess_string(self,string):

        # Clean and standardixe input text
        string = cleanText(string)

        if self.hparams.mark_newlines != 'false':
            # Newline characters in the string are informative about segmentation,
            # but are dropped by the tokenizer, so replace them with ";"
            string = re.sub(r'\n+',';',string)

        # Encode string to create input and attention mask
        encoded = self.tokenizer.encode_plus(string,max_length=self.hparams.max_len,padding='max_length',truncation=True)
        input_ids = torch.tensor(encoded['input_ids']).long()
        attention_mask = torch.tensor(encoded['attention_mask'])

        # Raise errors if anything is not padded properly
        assert len(input_ids) == self.hparams.max_len
        assert len(attention_mask) == self.hparams.max_len

        # Raise errors if any vectors are "empty"
        assert input_ids.max() > 0
        assert attention_mask.max() > 0

        return {'processed':string,
                'input_ids':input_ids,
                'attention_mask':attention_mask,
                }

    def preprocess_matches(self,df):
        if self.hparams.append_string_source:
            df['string'] = df['source'] + ' [SEP] ' + df['string']

        for i,string,matches in df[['string','org_strings']].itertuples():
            encoded = self.preprocess_string(string)
            input_ids = encoded['input_ids']
            attention_mask = encoded['attention_mask']

            # Build label vector from match substrings
            spans = torch.zeros_like(input_ids).float()
            starts = torch.zeros_like(input_ids).float()

            if matches and not pd.isnull(matches):
                matches = [cleanText(m) for m in matches.split('\n') if m.strip()]
                matches.sort(key=len,reverse=True)
                for match in matches:

                    encodedMatch = self.tokenizer.encode_plus(match)

                    # Note: Trim off [CLS] and [SEP] tokens
                    target = torch.tensor(encodedMatch['input_ids'][1:-1])

                    for start in findAll(input_ids,target):
                        # Only start the match if it is not inside another match
                        # (sometimes an issue with orgs that have short and long versions of their name)
                        if not spans[start]:
                            # Add the match
                            end = start + len(target)
                            spans[start:end] = 1
                            starts[start] = 1

                extracted = set(self.extractLabeled(encoded['processed'],spans,starts))
                if set(matches) != extracted:
                    print('\nWarning: Label construction failed (skipping observation)')
                    print('String:',string)
                    print('Encoded:',encoded['input_ids'])
                    print('Matches:',matches)
                    # print('Last target:',target)
                    # print('Spans:',spans)
                    # print('Starts:',starts)
                    print('Match locations:',list(findAll(input_ids,target)))
                    print('extracted:',extracted)
                    print('Pattern:',self.labelsToMatchPattern(spans,starts))

                    continue

            # Raise errors if anything is not padded properly
            assert len(spans) == self.hparams.max_len
            assert len(starts) == self.hparams.max_len

            yield {
                    'index':torch.tensor(i),
                    'input_ids':input_ids,
                    # 'processed': string,
                    'attention_mask':attention_mask,
                    'spans':spans,
                    'starts':starts
                    }

    def labelsToMatchPattern(self,spans,starts):
        pattern = ''.join('+' if starts[i] else ('-' if spans[i] else ' ') for i in range(1,len(spans)))
        return pattern

    def labelsToMatchLocations(self,spans,starts):
        pattern = self.labelsToMatchPattern(spans,starts)
        for m in re.finditer(r'[\+\-]\-*',pattern):
            yield m.start(),m.end()

    def extractLabeled(self,string,spans,starts):
        tokens = self.tokenizer.tokenize(string)
        for start,end in self.labelsToMatchLocations(spans,starts):
            parts = [t[2:] if t.startswith('##') else t for t in tokens[start:end]]
            for m in re.finditer(r'\s*'.join(re.escape(t) for t in parts),string):
                if m:
                    yield m.group(0)
                else:
                    print('\nWarning: Failed to find match substring')
                    print(string)
                    print(spans)

    def extract(self,strings,get_entropy=True,device='cpu'):

        strings = list(strings)
        input_loader = DataLoader(InputData(strings,self),batch_size=self.hparams.batch_size,drop_last=False,num_workers=self.hparams.num_workers)

        self.eval()
        self.to(device)
        with torch.no_grad():
            with tqdm(total=len(strings)) as pbar:
                for batch in input_loader:
                    input_ids = batch['input_ids'].to(device)
                    mask = batch['attention_mask'].to(device)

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
                        extracted = list(self.extractLabeled(processed,spans_hat[i],starts_hat[i]))
                        if get_entropy:
                            yield {'string':string,'extracted':extracted,'entropy':float(entropies[i].detach().cpu())}
                        else:
                            yield {'string':string,'extracted':extracted}

                    pbar.update(input_ids.shape[0])

    def prepare_data(self):
        trainDF = pd.read_csv(self.train_file)
        valDF = pd.read_csv(self.val_file)
        testDF = pd.read_csv(self.test_file)

        # Build tensor data
        self.train_data = list(self.preprocess_matches(trainDF))
        self.val_data = list(self.preprocess_matches(valDF))
        self.test_data = list(self.preprocess_matches(testDF))

    def train_dataloader(self):
        # return a dataloader of training data here
        return DataLoader(self.train_data,batch_size=self.hparams.batch_size,shuffle=True,drop_last=False,num_workers=self.hparams.num_workers)

    def val_dataloader(self):
        self.optimizer.zero_grad()
        self.optimizer.step()
        # return validation data loader here
        return DataLoader(self.val_data,batch_size=self.hparams.batch_size,drop_last=False,num_workers=self.hparams.num_workers)

    def test_dataloader(self):
        # return test dataloader here
        return DataLoader(self.test_data,batch_size=self.hparams.batch_size,drop_last=False,num_workers=self.hparams.num_workers)

    def training_step(self, batch, batch_idx):

        spans = batch['spans']
        starts = batch['starts']
        mask = batch['attention_mask']

        span_logits,start_logits = self(batch)
        loss = 0.5*F.binary_cross_entropy_with_logits(span_logits,spans,weight=mask,reduction='mean') \
             + 0.5*F.binary_cross_entropy_with_logits(start_logits,starts,weight=mask,reduction='mean')

        tqdm_dict = {"train_loss": loss}
        output = OrderedDict({
            "loss": loss,
            "progress_bar": {},
            "log": tqdm_dict
            })

        return output

    def score_batch(self,batch):

        spans = batch['spans']
        starts = batch['starts']
        mask = batch['attention_mask']

        span_logits,start_logits = self(batch)
        total_loss = F.binary_cross_entropy_with_logits(span_logits,spans,weight=mask,reduction='sum') \
                   + F.binary_cross_entropy_with_logits(start_logits,starts,weight=mask,reduction='sum')

        spans_hat = ((span_logits > 0)*mask).float()
        starts_hat = ((start_logits > 0)*mask).float()
        output = OrderedDict({'n_correct':0,'n_partial':0,'n_false':0,'n_missed':0,'perfect':0,
                                'total_loss':total_loss,'n_tokens':mask.sum(),'batch_size':spans.size(0)})

        for i in range(spans.size(0)):
            locs = set(self.labelsToMatchLocations(spans[i],starts[i]))
            locs_hat = set(self.labelsToMatchLocations(spans_hat[i],starts_hat[i]))
            partial = {loc for loc_hat in locs_hat for loc in locs if loc_hat != loc and loc_hat[1] > loc[0] and loc_hat[0] < loc[1]}

            output['n_correct'] += len(locs & locs_hat)
            output['n_partial'] += len(partial)
            output['n_false'] += len(locs ^ (locs_hat | partial))
            output['n_missed'] += len(locs - locs_hat)
            output['perfect'] += locs == locs_hat

            # if self.train_data[batch['index'][i]]:
            # train_string = self.train_data[batch['index'][i]]
            # if self.val_data[batch['index'][i]]:
            #     val_string = self.val_data[batch['index'][i]]
            # if self.test_data[batch['index'][i]]:
            #     test_string = self.test_data[batch['index'][i]]
            # processed = batch['processed'][i]
            # extracted = list(self.extractLabeled(processed,spans_hat[i],starts_hat[i]))
            # if locs == locs_hat and extracted:
            #     print(f'extracted: {extracted}')

            # if (locs or locs_hat) and np.random.uniform(0,1) < 0.05:
            #     print(self.labelsToMatchPattern(spans[i],starts[i]))
            #     print(self.labelsToMatchPattern(spans_hat[i],starts_hat[i]))
            #     print(locs)
            #     print(locs_hat)

            # assert ((spans_hat[i] == spans[i])*(starts_hat[i] == starts[i])).min() > 0 == (locs == locs_hat)

        return output

    def score_epoch(self,outputs,prefix=''):
        scores = {
                prefix + 'loss': 0.5 * sum([out['total_loss'] for out in outputs]) / sum([out['n_tokens'] for out in outputs]),
                prefix + 'perfect': sum([out['perfect'] for out in outputs]) / sum([out['batch_size'] for out in outputs]),
                prefix + 'n_correct':sum([out['n_correct'] for out in outputs]),
                prefix + 'n_partial':sum([out['n_partial'] for out in outputs]),
                prefix + 'n_false':sum([out['n_false'] for out in outputs]),
                prefix + 'n_missed':sum([out['n_missed'] for out in outputs])
                }
        return scores

    def validation_step(self,batch,batch_idx):
        return self.score_batch(batch)

    def validation_epoch_end(self,outputs):
        scores = self.score_epoch(outputs)

        self.scheduler.step(scores['loss'].detach().cpu())
        progress = {
                'val_loss':scores['loss'],
                'val_perfect':scores['perfect']
                }

        return {'progress_bar':progress,'log':scores,'val_loss':scores['loss']}

    def test_step(self,batch,batch_idx):
        return self.score_batch(batch)

    def test_epoch_end(self,outputs):
        scores = self.score_epoch(outputs)
        # scores = {k:v for k,v in self.score_epoch(outputs,'').detach().cpu()}
        return {'progress_bar':scores}

    def configure_optimizers(self):
        param_optimizer = list(self.named_parameters())

        no_decay = ["bias", "gamma", "beta"]
        optimizer_grouped_parameters = [
                {
                    "params": [p for n,p in param_optimizer if not any(nd in n for nd in no_decay)],
                    "weight_decay_rate": 0.01
                    },
                {
                    "params": [p for n,p in param_optimizer if any(nd in n for nd in no_decay)],
                    "weight_decay_rate": 0.0
                    },
                ]
        self.optimizer = torch.optim.AdamW(
                optimizer_grouped_parameters,
                lr=self.hparams.learning_rate,
                )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=0, verbose=True, factor=0.1)

        return self.optimizer


def get_args(args_list=[]):

    '''
    This is some annoying boilerplate code to allow training functions to be
    called from within python as well as the command line.

        - If called from python, args will be parsed from args_list
        - If called from command line, args will be parsed from command line
        - Model default hyperparameters are set in OrgExtractor.__init__

    '''
    # Set up arg parsing so that it can take a list of args or read from the command line
    parser = ArgumentParser()

    parser = OrgExtractor.add_extractor_args(parser)

    parser.add_argument('--checkpoint_path',type=str)
    parser.add_argument('--log_path',type=str)

    parser.add_argument('--from_checkpoint',type=str)
    parser.add_argument('--save_as',type=str,required=True)

    parser = pytorch_lightning.Trainer.add_argparse_args(parser)

    if __name__ == "__main__":
        args = parser.parse_args()
    else:
        args = parser.parse_args([str(arg) for arg in args_list])

    # Drop unused args to prevent overriding defaults set in OrgExtractor __init__ method
    model_args = {k:v for k,v in vars(args).items() if v is not None}

    return args,model_args


def train_extractor(args_list=[]):

    args,model_args = get_args(args_list)

    # Initialize the model
    model = OrgExtractor(**model_args)

    # Optional: Resume training from a checkpoint
    if args.from_checkpoint:
        model.load_from_checkpoint(args.from_checkpoint)

    # Configure trainer
    callbacks = []

    callbacks.append(
        EarlyStopping(
            monitor='val_loss',
            min_delta=1e-4,   # Minimum change required to register an improvement
            patience=5,   # Number of epochs after no change has occurred before the model stops
            mode='auto'))

    if args.checkpoint_path:
        callbacks.append(
            ModelCheckpoint(filepath=args.checkpoint_path))
        checkpoint_callback = True
    else:
        checkpoint_callback = False

    trainer = pytorch_lightning.Trainer.from_argparse_args(args,
                                                            callbacks=callbacks,
                                                            checkpoint_callback=checkpoint_callback)

    if args.log_path:
        pytorch_lightning.loggers.TensorBoardLogger(save_dir=Path(args.log_path))
    else:
        trainer.logger = None

    # Train the extractor
    trainer.fit(model)

    # Save the model
    trainer.save_checkpoint(Path(args.save_as))

    print(f"\nmodel saved as {args.save_as}\n")

    # Test the model
    trainer.test(model)

    return model


# def find_starting_lr(model):
#     # Some bugs, but might return valid value with more updates
#     # Used to compute the optimal learning rate
#     trainer = pytorch_lightning.Trainer()
#     lr_finder = trainer.lr_find(model, min_lr= 1e-10, max_lr=1e-1)
#     suggested_lr = lr_finder.suggestion() # lr with the sharpest downward slope
#
#     return suggested_lr


if __name__ == "__main__":

    train_extractor()
