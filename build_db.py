import os
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, BadZipFile
from tqdm import tqdm
import pandas as pd
from msgpack import loads
from inflection import underscore, camelize
import sqlite3
from datetime import datetime

import regcomments.data.docket_archives as archives
import regcomments.config as config
from regcomments.text.utilities import paragraphs_html_to_df


def initialize_db(db_file):
    db_connection = sqlite3.connect(db_file)
    # db_connection.isolation_level = "DEFERRED"
    db = db_connection.cursor()

    db.execute('pragma foreign_keys = 1')

    return db_connection,db


def get_paragraphs(paragraphs_archive):

    with ZipFile(paragraphs_archive, 'r', ZIP_DEFLATED) as paragraphs_zip:

        paragraph_dfs = []
        for f in paragraphs_zip.namelist():
            paragraphs_html = paragraphs_zip.read(f)
            paragraphs_df = paragraphs_html_to_df(paragraphs_html)

            # # Keep only body paragraphs
            # paragraphs_df = paragraphs_df[paragraphs_df['label'] == 'body'].copy()

            if len(paragraphs_df):

                paragraphs_df['comment_id'] = f.rsplit('-',1)[0]
                paragraphs_df['attachment_number'] = int(f.rsplit('-',1)[1].split('.')[0])
                paragraphs_df['paragraph_number'] = range(len(paragraphs_df))

                paragraphs_df = paragraphs_df.rename(columns={'label':'paragraph_label'})

                paragraph_dfs.append(paragraphs_df)

        if paragraph_dfs:
            docket_df = pd.concat(paragraph_dfs)

            # # Standardize whitespace
            # docket_df['text'] = docket_df['text'].apply(lambda s: re.sub(r'\s+',' ',s).strip())

            # Identify unique paragraphs
            grouper = docket_df.groupby('text')
            docket_df['paragraph_id'] = docket_df.groupby('text').ngroup()
            docket_paragraphs_df = grouper[['paragraph_id','text']].first()

            # fingerprints = [fingerprint(text) for text in docket_df['text']]
            # docket_df['group'] = vminhash.jaccard_cluster(fingerprints,threshold=0.9)
            # grouper = docket_df.groupby('group')
            # docket_df['paragraph_id'] = grouper.ngroup()
            # docket_paragraphs_df = grouper[['paragraph_id','text']].first()

            # Build index to unique paragraphs with matching id
            # IMPORTANT: columns must be in same order as comment_paragraphs db table!
            docket_index_df = docket_df[['comment_id','attachment_number','paragraph_number','paragraph_label','paragraph_id']]
            docket_index_df = docket_index_df.drop_duplicates()

            return docket_index_df, docket_paragraphs_df
        else:
            return None,None


def add_dockets(db):

    db.execute('''
        CREATE TABLE dockets
            (
                    docket_id TEXT NOT NULL PRIMARY KEY,
                agency_id TEXT NOT NULL,
                docket_type TEXT NOT NULL,
                title TEXT
            )
    ''')

    # Build dockets table
    dockets_df = pd.read_csv(Path(config.data_dir)/'regulations_gov'/'docket_index.csv')
    # print(dockets_df)
    dockets_df = dockets_df[['docket_id','agency_id','docket_type','title']]
    db.executemany('INSERT INTO dockets VALUES (?,?,?,?)',dockets_df.values)

    n_dockets = db.execute('SELECT COUNT(*) FROM dockets').fetchall()[0][0]
    print(f'Database now contains {n_dockets} docket records')


def add_documents(db):

    db.execute('''
        CREATE TABLE documents
            (
                document_id TEXT NOT NULL PRIMARY KEY,
                docket_id TEXT NOT NULL,
                frdoc_number TEXT,
                ''' \
                + '\n,'.join(f'{underscore(f)} TEXT' for f in config.optional_db_document_fields) \
                + '''
            )
    ''')

    # Build documents table
    dir = Path(config.data_dir)/'regulations_gov'/'documents'/'details'
    for docket_id in tqdm(archives.list_dockets(dir),desc='Building documents table'):
        for _,f,bytes in archives.iter_docket_files(dir,docket_id):
            details = loads(bytes)
            attributes = details['data']['attributes']

            document_id = f.rsplit('.',1)[0]
            frdoc_number = attributes.get('frDocNum',None)

            row = [document_id, docket_id, frdoc_number] \
                + [attributes.get(camelize(f),None) for f in config.optional_db_document_fields]

            db.execute(f"INSERT INTO documents VALUES ({','.join(['?']*len(row))})",row)

    n_documents = db.execute('SELECT COUNT(*) FROM documents').fetchall()[0][0]
    print(f'Database now contains {n_documents} document records')


def add_comments(db):

    db.execute('''
        CREATE TABLE comments
            (
                comment_id TEXT NOT NULL PRIMARY KEY,
                docket_id TEXT NOT NULL,
                document_id TEXT,
                count INT NOT NULL,
                ''' \
                + '\n,'.join(f'{underscore(f)} TEXT' for f in config.optional_db_comment_fields) \
                + '''
            )
    ''')

    # Build comments table
    dir = Path(config.data_dir)/'regulations_gov'/'comments'/'details'
    for docket_id in tqdm(archives.list_dockets(dir),desc='Building comments table'):
        for _,f,bytes in archives.iter_docket_files(dir,docket_id):
            details = loads(bytes)
            attributes = details['data']['attributes']

            comment_id = f.rsplit('.',1)[0]
            document_id = attributes.get('commentOnDocumentId',None)
            count = 1 + (attributes.get('duplicateComments',0) or 0)

            row = [comment_id, docket_id, document_id, count] \
                + [attributes.get(camelize(f),None) for f in config.optional_db_comment_fields]

            db.execute(f"INSERT INTO comments VALUES ({','.join(['?']*len(row))})",row)

    n_comments = db.execute('SELECT COUNT(*) FROM comments').fetchall()[0][0]
    print(f'Database now contains {n_comments} comment records')


def add_comment_paragraphs(db):

    db.execute('''
        CREATE TABLE paragraphs
            (
                paragraph_id INT PRIMARY KEY,
                text TEXT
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
                FOREIGN KEY(paragraph_id) REFERENCES paragraphs,
                FOREIGN KEY(comment_id) REFERENCES comments
            )
    ''')

    # Build paragraphs table
    dir = Path(config.data_dir)/'regulations_gov'/'comments'/'paragraphs'
    for docket_id in tqdm(archives.list_dockets(dir),desc='Building paragraph tables'):
        paragraphs_archive = dir/f'{docket_id}.zip'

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

        except BadZipFile:
            # If a zipfile is currently being written by another process,
            # it will raise a BadZipFile error. Skip docket and continue.
            print(f'BadZipFile: {docket_id}')
            # n_failed = 0

    n_comment_paragraphs = db.execute('SELECT COUNT(*) FROM comment_paragraphs').fetchall()[0][0]
    n_paragraphs = db.execute('SELECT COUNT(*) FROM paragraphs').fetchall()[0][0]
    print(f'Database now contains {n_comment_paragraphs} comment paragraphs ({n_paragraphs} unique),')


def main(args):

    db_file = Path(config.db_dir) / 'regcomments.db'

    os.makedirs(Path(config.db_dir), exist_ok=True)

    if os.path.isfile(db_file):
        # Rename existing db to create a backup
        backup_file = Path(config.db_dir) / f"regcomments_{datetime.today().strftime('%Y-%m-%d')}.db"
        print(f'Backing up existing db file as {backup_file}')
        os.rename(db_file,backup_file)

    # Initialize new corpus database
    db_connection,db = initialize_db(db_file)

    add_dockets(db)
    db_connection.commit()

    add_documents(db)
    db_connection.commit()

    add_comments(db)
    db_connection.commit()

    add_comment_paragraphs(db)
    db_connection.commit()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    # parser.add_argument('--test',action='store_true',dest='test')
    # parser.add_argument('--skip_db_backup',action='store_true',dest='skip_db_backup')
    # parser.add_argument('--similarity_threshold',type=float,default=0.9)
    # parser.add_argument('--root_dir',type=str,default=str(Path(config.data_dir)/'regulations_gov'))

    args = parser.parse_args()

    main(args)
