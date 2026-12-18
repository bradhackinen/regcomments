import os
from argparse import ArgumentParser
from pathlib import Path
import torch
import pandas as pd

import nama
from nama import load_similarity_model

from regcomments import config
from regcomments.commenters.org_extraction.org_extractor import OrgExtractor


def main(args):

    gpt_dir = Path(config.commenters_dir)/'gpt4_commenter_orgs'
    gold_df = (pd.concat([pd.read_csv(gpt_dir/f,na_filter=False) for f in os.listdir(gpt_dir)])
                .drop_duplicates(subset=['comment_id'])
                .reset_index(drop=True)
                .rename(columns={'orgs':'org_strings'}))

    # gold_df['org_strings'] = gold_df['orgs'].fillna('').apply(lambda x: [[s.strip()] for s in x.split('\n') if s.strip()])
    # gold_df['in_text'] = [all(org in text for group in orgs for org in group) 
    #                     for text,orgs in gold_df[['input_text','org_strings']].values]

    # gold_df = gold_df.iloc[8350:8400]
    # gold_df[gold_df['org_strings'].str.contains('CHURCH WORLD SERVICE')]

    # if args.sample:
    #     gold_df = gold_df.sample(args.sample,random_state=args.seed)

    gold_df['org_strings'] = ['\n'.join(org for org in orgs.split('\n') if org.strip()) for orgs in gold_df['org_strings']]

    gold_df['in_text'] = [all(org in text for org in orgs.split('\n')) 
                        for text,orgs in gold_df[['input_text','org_strings']].values]

    gold_df = gold_df.query('in_text')

    # gold_df = gold_df.sample(100)

    # Split train/test samples
    test_df = gold_df.head(args.n_test)
    train_df = gold_df[~gold_df['comment_id'].isin(test_df['comment_id'])]

    if args.n_train:
         train_df = train_df.head(args.n_train)

    # test_df = gold_df.sample(frac=0.1,random_state=args.seed)
    # train_df = gold_df[~gold_df['comment_id'].isin(test_df['comment_id'])]

    if args.test_only:
        print(f'Loading extractor model from {args.load_model_from}')
        extractor = OrgExtractor(**config.org_extractor_args)
        # extractor.load_state_dict(torch.load(args.load_model_from,map_location='cpu',weights_only=False).state_dict())
        extractor = torch.load(args.load_model_from)
        extractor.__dict__.update(config.org_extractor_args)
        extractor.to(args.device)

    else:

        print('Training org extractor')
        extractor = OrgExtractor(**config.org_extractor_args)
        extractor.to(args.device)

        extractor.train_extractor(train_df,**config.org_extractor_training_args)

        print(f'Saving trained extractor model as {args.save_model_as}')
        os.makedirs(os.path.dirname(args.save_model_as), exist_ok=True)
        torch.save(extractor,args.save_model_as)


    if not args.no_test:
        print('Running extractor test')
        similarity_model = load_similarity_model(config.nama_model_path)

        if args.fp16:
            extractor.half()

        test_results_df,test_scores = extractor.test_extractor(test_df,similarity_model)

        print('\nTest scores:')
        print('\t'+'\n\t'.join(f'{k}: {v}' for k,v in test_scores.items()))

        print(f'Saving test results as {args.save_test_as}')
        test_results_df.to_csv(args.save_test_as,index=False)


parser = ArgumentParser()

parser.add_argument('--save_model_as',type=str,default=Path(config.commenters_dir)/'org_extractor_model.bin')
parser.add_argument('--load_model_from',type=str,default=Path(config.commenters_dir)/'org_extractor_model.bin')
parser.add_argument('--seed',type=int,default=1)
parser.add_argument('--n_test',type=int,default=config.org_extractor_training_args.get('n_test',1000))
parser.add_argument('--n_train',type=int,default=config.org_extractor_training_args.get('n_train',0))
# parser.add_argument('--org_strings_file',type=str,default=str(Path(config.commenters_dir)/'extracted_org_strings.txt'))
# parser.add_argument('--processed_comments_file',type=str,default=str(Path(config.commenters_dir)/'processed_comments.txt'))
parser.add_argument('--test_only',dest='test_only',action='store_true')
parser.add_argument('--no_test',dest='no_test',action='store_true')
parser.add_argument('--save_test_as',type=str,default=Path(config.commenters_dir)/'comment_orgs_test.csv')
parser.add_argument('--device',type=str,default=config.org_extractor_args.get('device','cpu'))
parser.add_argument('--fp16',dest='fp16',action='store_true')

args = parser.parse_args()

main(args)
