from pathlib import Path
from regcomments import config
import sqlite3
import pandas as pd

db_connection = sqlite3.connect(str(Path(config.db_dir) / 'regcomments.db'))

# def get_query(query,params=None):
#
#     db_connection = sqlite3.connect(str(Path(config.db_dir) / 'regcomments.db'))
#     db_cursor = db_connection.cursor()
#
#     return db_cursor.execute(query,params).fetchall()
#


def get_query_dict(query,params=None):

    db_connection = sqlite3.connect(str(Path(config.db_dir) / 'regcomments.db'))
    db_connection.row_factory = sqlite3.Row
    db_cursor = db_connection.cursor()

    return db_cursor.execute(query,params).fetchall()


def get_query_df(query,params=None):
    return pd.read_sql_query(query,db_connection,params=params)


def get_comments_df(comment_ids=None,
                    fields=['comment_id','docket_id','document_id','count']
                    ):

    if comment_ids is None:
        query = f'''
                SELECT ({','.join(['?']*len(fields))})
                FROM comments
                '''
        params = [f"{c}" for c in fields]
    else:
        query = f'''
                SELECT ({','.join(['?']*len(fields))})
                FROM comments
                WHERE comment_id IN ({','.join(['?']*len(comment_ids))})
                '''
        params = [f"{c}" for c in fields + comment_ids]

    return get_query_df(query,params)


def get_comment_paragraphs_df(comment_ids):
    if isinstance(comment_ids, str):
        comment_ids = [comment_ids]

    query = f'''
            SELECT comment_id, attachment_number, paragraph_number, paragraph_label, comment_paragraphs.paragraph_id, text
            FROM comment_paragraphs
            INNER JOIN paragraphs
            ON comment_paragraphs.paragraph_id = paragraphs.paragraph_id
            WHERE comment_paragraphs.comment_id IN ({','.join(['?']*len(comment_ids))})
            '''

    params = [f"{c}" for c in comment_ids]

    return get_query_df(query,params)



# get_comment_paragraphs(['FDA-2013-N-0461-1447','FDA-2013-N-0461-0550'])
