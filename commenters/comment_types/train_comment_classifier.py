import os
from argparse import ArgumentParser
from pathlib import Path
import torch
import pandas as pd

from regcomments import config
from regcomments.commenters.classifiers import CommentClassifier


def main(args):

    n_test = args.n_test
    n_train = args.n_train

    gpt_dir = Path(config.commenters_dir)/'gpt4_comment_types'
    gold_df = (pd.concat([pd.read_csv(gpt_dir/f) for f in os.listdir(gpt_dir)])
                [['comment_id','comment_type']]
                .rename(columns={'comment_type':'label'})
                .drop_duplicates()
                .dropna(subset=['label'])
                .sample(frac=1,random_state=args.seed))

    gold_df['label'].value_counts()


    # Split train/test samples
    test_df = gold_df.head(n_test)
    train_df = gold_df[~gold_df['comment_id'].isin(test_df['comment_id'])]

    if config.comment_classifier_training_args.get('oversample',False):
        # Over-sample the minority classes

        class_n = train_df['label'].value_counts(normalize=True)
        class_n = class_n**0.5
        class_n = (args.n_train*class_n/class_n.sum()).astype(int)

        train_df = pd.concat([train_df.query(f'label=="{label}"').sample(n,replace=True,random_state=args.seed)
                                for label,n in class_n.items()])

        train_df['label'].value_counts(normalize=True)

    elif args.n_train:
         train_df = train_df.head(args.n_train)


    if args.test_only:
        print(f'Loading classifier model from {args.load_model_from}')
        # classifier = CommentClassifier(**config.comment_classifier_args)
        # classifier.load_state_dict(torch.load(args.load_model_from,map_location='cpu').state_dict())
        classifier = torch.load(args.load_model_from,weights_only=False)
        classifier.__dict__.update(config.comment_classifier_args)
        classifier.to(args.device)

    else:

        print('Training comment classifier')
        classifier = CommentClassifier(**config.comment_classifier_args)
        classifier.to(args.device)

        classifier.train_classifier(train_df,**config.comment_classifier_training_args)

        print(f'Saving trained classifier model as {args.save_model_as}')
        os.makedirs(os.path.dirname(args.save_model_as), exist_ok=True)
        torch.save(classifier,args.save_model_as)


    if not args.no_test:
        print('Running comment classification test')

        if args.fp16:
            classifier.half()

        test_results_df,test_scores = classifier.test_classifier(test_df)

        print('\nTest scores:')
        print('\t'+'\n\t'.join(f'{k}: {v}' for k,v in test_scores.items()))

        print(f'Saving test results as {args.save_test_as}')
        test_results_df.to_csv(args.save_test_as,index=False)





parser = ArgumentParser()

parser.add_argument('--save_model_as',type=str,default=Path(config.commenters_dir)/'comment_classifier_model.bin')
parser.add_argument('--load_model_from',type=str,default=Path(config.commenters_dir)/'comment_classifier_model.bin')
parser.add_argument('--seed',type=int,default=1)
parser.add_argument('--n_test',type=int,default=config.comment_classifier_training_args.get('n_test',1000))
parser.add_argument('--n_train',type=int,default=config.comment_classifier_training_args.get('n_train',0))
parser.add_argument('--test_only',dest='test_only',action='store_true')
parser.add_argument('--no_test',dest='no_test',action='store_true')
parser.add_argument('--save_test_as',type=str,default=Path(config.commenters_dir)/'comment_classification_test.csv')
parser.add_argument('--device',type=str,default=config.comment_classifier_args.get('device','cpu'))
parser.add_argument('--fp16',dest='fp16',action='store_true')

args = parser.parse_args()

main(args)
