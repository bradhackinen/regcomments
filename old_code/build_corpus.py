"""
The script builds corpus as a SQLite database

Tables:
- paragraphs
- comments


-corpus.txt: Contains all unique paragraphs in the docket, with one paragraph per line
-index.csv: A table identifying the paragraphs in each comment_id

"""

import os
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, BadZipFile
from tqdm import tqdm
import pandas as pd
import re
import shutil
import sqlite3

import vminhash

import regcomments.data.docket_archives as archives
import regcomments.config as config
from regcomments.text.utilities import fingerprint, paragraphs_html_to_df




# db.execute('''
#     CREATE TABLE comments
#         (
#             comment_id TEXT NOT NULL PRIMARY KEY,
#             docket_id TEXT NOT NULL,
#             agency_id TEXT,
#             receive_date TEXT,
#             posted_date TEXT,
#             comment_on
#
#             PRIMARY KEY(comment_id, attachment_number, paragraph_number),
#             FOREIGN KEY(comment_id) REFERENCES comment
#         )
# ''')
#
#
# db.execute('''
#     CREATE TABLE dockets
#         (
#             docket_id TEXT NOT NULL,
#             comment_id TEXT NOT NULL
#             PRIMARY KEY(comment_id, attachment_number, paragraph_number),
#             FOREIGN KEY(comment_id) REFERENCES comment
#         )
# ''')

# # Try adding a row of data
# db.execute('insert into paragraphs values (?,?)',(0,'Hello world, this is a test!'))
#
# db.execute('select * from paragraphs').fetchall()
# db.execute('select * from comment_paragraphs WHERE comment_id = "FDA-2013-N-0461-1447"').fetchall()
# db.execute('''
#     SELECT text
#     FROM comment_paragraphs
#     INNER JOIN paragraphs
#     ON comment_paragraphs.paragraph_id = paragraphs.paragraph_id
#     WHERE comment_paragraphs.comment_id = "FDA-2013-N-0461-1447"
#     ''').fetchall()
# db.execute('SELECT COUNT(*) FROM comment_paragraphs').fetchall()

# db_connection.close()

def initialize_db(corpus_file):
    db_connection = sqlite3.connect(corpus_file)
    db = db_connection.cursor()

    db.execute('pragma foreign_keys = 1')

    db.execute('''
        CREATE TABLE paragraphs
            (
                paragraph_id INT PRIMARY KEY,
                text TEXT
            )
    ''')

    db.execute('''
        CREATE TABLE docket_paragraphs
            (
                docket_id TEXT,
                paragraph_id INT,
                FOREIGN KEY(paragraph_id) REFERENCES paragraphs
            )
    ''')

    db.execute('''
        CREATE TABLE comment_paragraphs
            (
                comment_id TEXT NOT NULL,
                attachment_number INT NOT NULL,
                paragraph_number INT NOT NULL,
                paragraph_label TEXT,
                paragraph_id INT NOT NULL,
                PRIMARY KEY(comment_id, attachment_number, paragraph_number),
                FOREIGN KEY(paragraph_id) REFERENCES paragraphs
            )
    ''')

    db_connection.commit()

    return db_connection,db


def get_paragraphs(paragraphs_archive):

    with ZipFile(paragraphs_archive, 'r', ZIP_DEFLATED) as paragraphs_zip:

        paragraph_dfs = []
        for f in paragraphs_zip.namelist():
            paragraphs_html = paragraphs_zip.read(f)
            paragraphs_df = paragraphs_html_to_df(paragraphs_html)

            # Keep only body paragraphs
            paragraphs_df = paragraphs_df[paragraphs_df['label'] == 'body'].copy()

            if len(paragraphs_df):

                paragraphs_df['comment_id'] = f.rsplit('-',1)[0]
                paragraphs_df['attachment_number'] = int(f.rsplit('-',1)[1].split('.')[0])
                paragraphs_df['paragraph_number'] = range(len(paragraphs_df))

                paragraphs_df = paragraphs_df.rename(columns={'label':'paragraph_label'})

                paragraph_dfs.append(paragraphs_df)

        if paragraph_dfs:
            docket_df = pd.concat(paragraph_dfs)

            # Identify unique paragraphs
            fingerprints = [fingerprint(text) for text in docket_df['text']]
            docket_df['group'] = vminhash.jaccard_cluster(fingerprints,threshold=0.9)
            grouper = docket_df.groupby('group')
            docket_df['paragraph_id'] = grouper.ngroup()
            docket_paragraphs_df = grouper[['paragraph_id','text']].first()

            # Build index to unique paragraphs with matching id
            # IMPORTANT: columns must be in same order as comment_paragraphs db table!
            docket_index_df = docket_df[['comment_id','attachment_number','paragraph_number','paragraph_label','paragraph_id']]
            docket_index_df = docket_index_df.drop_duplicates()

            return docket_index_df, docket_paragraphs_df
        else:
            return None,None


def main(args):

    if args.test:
        dir = Path(config.project_dir)/'test'/'text_extraction'
        corpus_file = dir/'corpus.db'
    else:
        dir = Path(args.root_dir)/'comments'
        corpus_file = Path(config.db_dir) / 'corpus.db'

    # os.makedirs(Path(config.db_dir), exist_ok=True)

    if os.path.exists(corpus_file):

        if args.overwrite:
            os.remove(corpus_file)
            # Initialize new corpus database (wiping out any existing version)
            db_connection,db = initialize_db(corpus_file)
        else:
            db_connection = sqlite3.connect(corpus_file)
            db = db_connection.cursor()
    else:
        db_connection,db = initialize_db(corpus_file)

    # n_existing = 0
    # n_compiled = 0
    # n_failed = 0
    for docket_id in tqdm(archives.list_dockets(dir/'paragraphs'),desc='Building'):
        paragraphs_archive = dir/'paragraphs'/f'{docket_id}.zip'

        # TODO: Remove any existing docket paragraphs

        try:
            index_df,paragraphs_df = get_paragraphs(paragraphs_archive)

            if index_df is not None:

                # Shift paragraph ids so that the do not overlap with any existing rows
                max_id = db.execute('SELECT MAX(paragraph_id) as max_id FROM paragraphs').fetchall()[0][0]
                if max_id is not None:
                    index_df['paragraph_id'] += max_id + 1
                    paragraphs_df['paragraph_id'] += max_id + 1

                # Add paragraphs to db
                db.executemany('INSERT INTO paragraphs VALUES (?,?)',paragraphs_df.values)

                # Add index to db
                db.executemany('INSERT INTO comment_paragraphs VALUES (?,?,?,?,?)',index_df.values)

                # Track dockets
                db_connection.commit()

        except BadZipFile:
            # If a zipfile is currently being written by another process,
            # it will raise a BadZipFile error. Skip docket and continue.
            print(f'BadZipFile: {docket_id}')
            # n_failed = 0

    # print(f'Found corpus files for {n_existing} dockets')
    # print(f'Created corpus files for {n_compiled} new dockets ({n_failed} failed)')


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--test',action='store_true',dest='test')
    parser.add_argument('--overwrite',action='store_true',dest='overwrite')
    parser.add_argument('--similarity_threshold',type=float,default=0.9)
    parser.add_argument('--root_dir',type=str,default=str(Path(config.data_dir)/'regulations_gov'))

    args = parser.parse_args()

    main(args)

# else:
#     # Test code for interactive debugging
#     docket_id = 'EPA-HQ-OPPT-2004-0111'
#
#     dir = Path(config.project_dir)/'test'/'text_extraction'
#     docket_dir = dir/'corpus'/docket_id
#     paragraphs_file = dir/'paragraphs'/f'{docket_id}.zip'
#     f = 'EPA-HQ-OPPT-2004-0111-0029-1.html'
#
#     with ZipFile(paragraphs_file, 'r', ZIP_DEFLATED) as paragraphs_zip:
#         for f in paragraphs_zip.namelist():
#             paragraphs_html = paragraphs_zip.read(f)
#
#             paragraphs_df = paragraphs_html_to_df(paragraphs_html)
#
#             body_df = paragraphs_df[paragraphs_df['label'] == 'body'][['text']].copy()
#
#             body_df['text'] = [re.sub(r'\s+',' ',s).strip() for s in body_df['text']]
#
#             df = body_df[body_df['text'].str.contains('clarify')]
#
#             if len(df):
#                 print(f)
#                 print(df['text'].values[0])
