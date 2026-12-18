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
    classifier.__dict__.update(config.org_role_classifier_args)
    classifier.to(args.device)

    if args.fp16:
        classifier.half()


    db = sqlite3.connect(config.db_file)

    if args.overwrite_all:
        db.execute('DROP TABLE IF EXISTS org_roles')


    db.execute('''
        CREATE TABLE IF NOT EXISTS org_roles
            (
                comment_id TEXT NOT NULL,
                org_string TEXT NOT NULL,
                org_role TEXT NOT NULL,
                FOREIGN KEY(comment_id) REFERENCES comments
            )
    ''')


    db.execute('''
            CREATE INDEX IF NOT EXISTS idx_org_role_comment_id
            ON org_roles (comment_id)
            ''')



    existing = {r for r in db.execute('SELECT comment_id,org_string FROM org_roles').fetchall()}
    remaining = {r for r in db.execute('SELECT comment_id,org_string FROM comment_org_strings').fetchall() if r not in existing}
    print(f'Found existing classification data for {len(existing)} comment orgs.')
    
    remaining = list(remaining)

    with tqdm(total=len(remaining),desc='Classifying remaining comment org roles') as pbar:
        
        # Alternate between predicting and committing to avoid issues with db locking
        for i in range(0,len(remaining),args.db_batch_size):

            batch_df = pd.DataFrame(remaining[i:i+args.db_batch_size],columns=['comment_id','org_string'])

            results = list(classifier.predict(batch_df,num_workers=4))

            db.executemany('INSERT INTO org_roles VALUES (?,?,?)',
                           [(result['comment_id'],result['org_string'],result['predicted']) for result in results])
            db.commit()

            pbar.update(len(batch_df))

    print(f"Classified {len(remaining)} comment org roles")




parser = ArgumentParser()

parser.add_argument('--load_model_from',type=str,default=Path(config.commenters_dir)/'org_role_model.bin')
parser.add_argument('--device',type=str,default=config.org_role_classifier_args.get('device','cpu'))
parser.add_argument('--fp16',dest='fp16',action='store_true')
parser.add_argument('--overwrite_all',dest='overwrite_all',action='store_true')
parser.add_argument('--db_batch_size',type=int,default=100000)


args = parser.parse_args()

main(args)
