from argparse import ArgumentParser
from pathlib import Path
import pandas as pd
import sqlite3
import torch
from tqdm import tqdm

from regcomments import config
from regcomments.commenters.org_extraction.org_extractor import OrgExtractor


def main(args):

    # load extractor
    extractor = OrgExtractor(**config.org_extractor_args)
    extractor.load_state_dict(torch.load(args.load_model_from,map_location='cpu',weights_only=False).state_dict())
    # extractor = torch.load(args.load_model_from)
    extractor.__dict__.update(config.org_extractor_args)
    extractor.to(args.device)

    if args.fp16:
        extractor.half()


    db = sqlite3.connect(config.db_file)

    if args.overwrite_all:
        db.execute('DROP TABLE IF EXISTS comment_org_strings')
        db.execute('DROP TABLE IF EXISTS comment_org_extraction')


    db.execute('''
        CREATE TABLE IF NOT EXISTS comment_org_strings
            (
                comment_id TEXT NOT NULL,
                org_string TEXT NOT NULL,
                entropy REAL,
                FOREIGN KEY(comment_id) REFERENCES comments
            )
    ''')


    db.execute('''
            CREATE INDEX IF NOT EXISTS idx_comment_org_strings_comment_id
            ON comment_org_strings (comment_id)
            ''')


    db.execute('''
        CREATE TABLE IF NOT EXISTS comment_org_extraction
            (
                comment_id TEXT PRIMARY KEY NOT NULL,
                n_org_strings INT NOT NULL,
                total_entropy REAL,
                from_manual INT NOT NULL,
                FOREIGN KEY(comment_id) REFERENCES comments
            )
    ''')



    # # Add manual orgs
    # print('Updating manual org strings')
    # manual_df = pd.read_csv(args.manual_orgs_file)


    # n_manual = 0
    # for comment_id,org_strings in manual_df[['comment_id','org_strings']].values:
    #     db.execute('DELETE FROM comment_org_strings WHERE comment_id==?',(comment_id,))
    #     db.execute('DELETE FROM comment_org_extraction WHERE comment_id==?',(comment_id,))

    #     if pd.notnull(org_strings):
    #         org_strings = [s for s in org_strings.split('\n') if s]
    #     else:
    #         org_strings = []

    #     for s in org_strings:
    #         db.execute('INSERT INTO comment_org_strings VALUES (?,?,?)',(comment_id,s,None))

    #     db.execute('INSERT INTO comment_org_extraction VALUES (?,?,?,?)',(comment_id,len(org_strings),None,1))
    #     n_manual += 1

    # db.commit()

    # print(f'Updated manual org strings for {n_manual} comments')



    existing = {r[0] for r in db.execute('SELECT comment_id FROM comment_org_extraction').fetchall()}
    remaining = {r[0] for r in db.execute('SELECT comment_id FROM comments').fetchall() if r[0] not in existing}
    print(f'Found existing org_string data for {len(existing)} comments.')
    
    print(f'Extracting org strings for {len(remaining)} remaining comments')

    with open(args.bad_orgs_file,'r') as f:
        bad_orgs = {s.lower().strip() for s in f.readlines()}


    n_extracted = 0
    n_comments = 0
    for result in extractor.extract(remaining):
        comment_id = result['comment_id']

        n_strings = 0
        for extracted in result['extracted']:
            s = extracted['string']
            if (len(s) > 1) and not s.isdigit() and (s.lower() not in bad_orgs):

                db.execute('INSERT INTO comment_org_strings VALUES (?,?,?)',(comment_id,s,extracted['local_entropy']))

                n_strings += 1

        db.execute('INSERT INTO comment_org_extraction VALUES (?,?,?,?)',(comment_id,n_strings,result['total_entropy'],0))

        n_extracted += n_strings
        n_comments += 1

        if not n_extracted % 1000:
            db.commit()
    
    db.commit()

    print(f"Extracted {n_extracted} org strings from {n_comments} comments")




parser = ArgumentParser()

parser.add_argument('--manual_orgs_file',type=str,default=str(Path(config.commenters_dir)/'manual_commenter_orgs.csv'))
parser.add_argument('--bad_orgs_file',type=str,default=str(Path(config.commenters_dir)/'bad_orgs.txt'))
parser.add_argument('--load_model_from',type=str,default=Path(config.commenters_dir)/'org_extractor_model.bin')
parser.add_argument('--device',type=str,default=config.org_extractor_args.get('device','cpu'))
parser.add_argument('--fp16',dest='fp16',action='store_true')
parser.add_argument('--overwrite_all',dest='overwrite_all',action='store_true')


args = parser.parse_args()

main(args)
