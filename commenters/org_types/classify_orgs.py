from argparse import ArgumentParser
from pathlib import Path
import pandas as pd
import sqlite3
import torch
from tqdm import tqdm

from regcomments import config
from regcomments.commenters.classifiers import OrgClassifier


def main(args):

    classifier = torch.load(args.load_model_from,weights_only=False)
    classifier.__dict__.update(config.org_classifier_args)
    classifier.to(args.device)

    if args.fp16:
        classifier.half()


    db = sqlite3.connect(config.db_file)

    if args.overwrite_all:
        db.execute('DROP TABLE IF EXISTS org_types')


    db.execute('''
        CREATE TABLE IF NOT EXISTS org_types
            (
                comment_id TEXT NOT NULL,
                org_string TEXT NOT NULL,
                org_type TEXT NOT NULL,
                FOREIGN KEY(comment_id) REFERENCES comments
            )
    ''')


    db.execute('''
            CREATE INDEX IF NOT EXISTS idx_org_type_comment_id
            ON org_types (comment_id)
            ''')



    existing = {r for r in db.execute('SELECT comment_id,org_string FROM org_types').fetchall()}
    remaining = {r for r in db.execute('SELECT comment_id,org_string FROM comment_org_strings').fetchall() if r not in existing}
    print(f'Found existing classification data for {len(existing)} comment orgs.')
    
    remaining = list(remaining)

    with tqdm(total=len(remaining),desc='Classifying remaining comment orgs') as pbar:
        
        # Alternate between predicting and committing to avoid issues with db locking
        for i in range(0,len(remaining),args.db_batch_size):

            batch_df = pd.DataFrame(remaining[i:i+args.db_batch_size],columns=['comment_id','org_string'])

            results = list(classifier.predict(batch_df,num_workers=4))

            db.executemany('INSERT INTO org_types VALUES (?,?,?)',
                           [(result['comment_id'],result['org_string'],result['predicted']) for result in results])
            db.commit()

            pbar.update(len(batch_df))



    # for i in tqdm(range(0,len(remaining),args.db_batch_size),desc='Classifying remaining comments'):

    #     batch = remaining[i:i+args.db_batch_size]
    #     db.executemany('INSERT INTO comment_type VALUES (?,?)',[(c,'') for c in batch])
    #     db.commit()



    # print(f'Classifying {len(remaining)} remaining comments')
    # n_comments = 0
    # for result in classifier.predict(remaining,num_workers=4):

    #     db.execute('INSERT INTO comment_type VALUES (?,?)',(result['comment_id'],result['predicted']))

    #     n_comments += 1

    #     if not n_comments % 100000:
    #         db.commit()
    
    # db.commit()

    print(f"Classified {len(remaining)} comment orgs")




parser = ArgumentParser()

parser.add_argument('--load_model_from',type=str,default=Path(config.commenters_dir)/'org_classifier_model.bin')
parser.add_argument('--device',type=str,default=config.comment_classifier_args.get('device','cpu'))
parser.add_argument('--fp16',dest='fp16',action='store_true')
parser.add_argument('--overwrite_all',dest='overwrite_all',action='store_true')
parser.add_argument('--db_batch_size',type=int,default=100000)


args = parser.parse_args()

main(args)
