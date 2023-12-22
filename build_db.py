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


def add_dockets(db,source):

    db.execute('''
        CREATE TABLE IF NOT EXISTS dockets
            (
                docket_id TEXT NOT NULL PRIMARY KEY,
                source TEXT NOT NULL,
                agency_id TEXT NOT NULL,
                docket_type TEXT NOT NULL,
                title TEXT
            )
    ''')

    # Build dockets table
    dockets_df = (pd.read_csv(Path(config.index_dir)/source/'dockets.csv')
                        .assign(source=source))
    print(dockets_df)
    dockets_df = dockets_df[['docket_id','source','agency_id','docket_type','title']]
    db.executemany('INSERT INTO dockets VALUES (?,?,?,?)',dockets_df.values)

    db.commit()

    n_dockets = db.execute('SELECT COUNT(*) FROM dockets').fetchall()[0][0]
    print(f'Database now contains {n_dockets} docket records')


def get_attribute(attributes,field):
    """Gets an attribute by field name, converting to camelcase if necessary"""
    return attributes.get(field,attributes.get(camelize(field,False),None))


def add_documents(db,source):

    db.execute('''
        CREATE TABLE IF NOT EXISTS documents
            (
                document_id TEXT NOT NULL PRIMARY KEY,
                source TEXT NOT NULL,
                docket_id TEXT NOT NULL,
                frdoc_number TEXT,
                ''' \
                + '\n,'.join(f'{underscore(f)} TEXT' for f in config.db_document_fields) \
                + '''
            )
    ''')

    db.execute('''
        CREATE TABLE IF NOT EXISTS comment_org_extraction
            (
                comment_id TEXT NOT NULL,
                n_org_strings INT NOT NULL,
                total_entropy REAL,
                from_manual INT NOT NULL,
                FOREIGN KEY(comment_id) REFERENCES comments
            )
    ''')


    # Build documents table
    meta_dir = Path(config.meta_dir)/source/'documents'
    for docket_id in tqdm(archives.list_dockets(meta_dir),desc='Building documents table'):

        # Skip temporary dockets
        if docket_id.endswith('_FRDOC_0001'):
            continue

        for _,f,meta_bytes in archives.iter_docket_files(meta_dir,docket_id):
            meta = loads(meta_bytes)
            attributes = meta['data']['attributes']

            document_id = f.rsplit('.',1)[0]
            frdoc_number = attributes.get('frDocNum',None)

            row = [document_id,source,docket_id,frdoc_number] \
                + [get_attribute(attributes,f) for f in config.db_document_fields]

            db.execute(f"INSERT INTO documents VALUES ({','.join(['?']*len(row))})",row)

    db.commit()

    n_documents = db.execute('SELECT COUNT(*) FROM documents').fetchall()[0][0]
    print(f'Database now contains {n_documents} document records')


def add_comments(db,source):

    db.execute('''
        CREATE TABLE IF NOT EXISTS comments
            (
                comment_id TEXT NOT NULL PRIMARY KEY,
                source TEXT NOT NULL,
                docket_id TEXT NOT NULL,
                count INT NOT NULL,
                ''' \
                + '\n,'.join(f'{underscore(f)} TEXT' for f in config.db_comment_fields) \
                + '''
            )
    ''')

    db.execute('''
            CREATE INDEX IF NOT EXISTS idx_comments_docket_id
            ON comments (docket_id)
            ''')


    db.execute('''
    CREATE TABLE IF NOT EXISTS document_comments
        (
            document_id TEXT NOT NULL,
            comment_id TEXT NOT NULL,
            FOREIGN KEY(document_id) REFERENCES documents,
            FOREIGN KEY(comment_id) REFERENCES comments
        )
    ''')

    db.execute('''
            CREATE INDEX IF NOT EXISTS idx_document_comments_comment_id
            ON document_comments (comment_id)
            ''')

    db.execute('''
            CREATE INDEX IF NOT EXISTS idx_document_comments_document_id
            ON document_comments (document_id)
            ''')


    # Build comments table
    meta_dir = Path(config.meta_dir)/source/'comments'
    existing = set()
    for docket_id in tqdm(archives.list_dockets(meta_dir),desc='Building comments table'):

        # Skip temporary dockets
        if docket_id.endswith('_FRDOC_0001'):
            continue

        for _,f,meta_bytes in archives.iter_docket_files(meta_dir,docket_id):
            meta = loads(meta_bytes)
            attributes = meta['data']['attributes']

            comment_id = f.rsplit('.',1)[0]

            if comment_id in existing:
                print(f'Warning: Duplicate comment_id "{comment_id}"')
                continue
            count = 1 + (attributes.get('duplicateComments',0) or 0)

            row = [comment_id,source,docket_id,count] \
                + [get_attribute(attributes,f) for f in config.db_comment_fields]

            db.execute(f"INSERT INTO comments VALUES ({','.join(['?']*len(row))})",row)


            if 'commentOnDocumentId' in attributes:
                document_ids = [attributes['commentOnDocumentId']]
            elif 'comment_on_document_ids' in attributes:
                document_ids = attributes['comment_on_document_ids']
            else:
                document_ids = []

            if document_ids:
                rows = [(document_id,comment_id) for document_id in document_ids]
                db.executemany(f"INSERT INTO document_comments VALUES (?,?)",rows)

            
            existing.add(comment_id)


    db.commit()

    n_comments = db.execute('SELECT COUNT(*) FROM comments').fetchall()[0][0]
    print(f'Database now contains {n_comments} comment records')


def add_comment_paragraphs(db,source):

    db.execute('''
        CREATE TABLE IF NOT EXISTS paragraphs
            (
                paragraph_id INT PRIMARY KEY,
                text TEXT
            )
    ''')

    db.execute('''
        CREATE TABLE IF NOT EXISTS comment_paragraphs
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

    db.execute('''
            CREATE INDEX IF NOT EXISTS idx_comment_paragraphs_comment_id
            ON comment_paragraphs (comment_id)
            ''')


    # Build paragraphs table
    paragraph_dir = Path(config.paragraphs_dir)/source/'comments'
    for docket_id in tqdm(archives.list_dockets(paragraph_dir),desc='Building paragraph tables'):

        # Skip temporary dockets
        if docket_id.endswith('_FRDOC_0001'):
            continue

        paragraphs_archive = paragraph_dir/f'{docket_id}.zip'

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

    db.commit()

    n_comment_paragraphs = db.execute('SELECT COUNT(*) FROM comment_paragraphs').fetchall()[0][0]
    n_paragraphs = db.execute('SELECT COUNT(*) FROM paragraphs').fetchall()[0][0]
    print(f'Database now contains {n_comment_paragraphs} comment paragraphs ({n_paragraphs} unique)')


def main(args):


    if os.path.isfile(config.db_file):
        if args.overwrite_all:
            print('Removing existing database file')
            os.remove(config.db_file)
        else:
            print('Warning: db file already exists')    
            # return
        # else:
        #     # Rename existing db to create a backup
        #     backup_file = Path(config.db_dir) / f"regcomments_{datetime.today().strftime('%Y-%m-%d')}.db"
        #     print(f'Backing up existing db file as {backup_file}')
        #     os.rename(config.db_file,backup_file)

    
    db = sqlite3.connect(config.db_file)

    # if 'regulations_gov' in args.sources:
    #     add_dockets(db,source='regulations_gov')

    for source in args.sources:
        print(f'Adding {source} data to database')
        add_documents(db,source)
        add_comments(db,source)
        add_comment_paragraphs(db,source)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--sources',type=str,nargs='*',default=['regulations_gov','sec'])
    parser.add_argument('--overwrite_all',action='store_true',dest='overwrite_all')

    # parser.add_argument('--test',action='store_true',dest='test')
    # parser.add_argument('--skip_db_backup',action='store_true',dest='skip_db_backup')
    # parser.add_argument('--similarity_threshold',type=float,default=0.9)
    # parser.add_argument('--root_dir',type=str,default=str(Path(config.data_dir)/'regulations_gov'))

    args = parser.parse_args()

    main(args)
