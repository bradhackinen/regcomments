# import os
# from pathlib import Path
# from regcomments import config
# import sqlite3
# import pandas as pd
# from inflection import underscore

# if os.path.isfile(config.db_file):

#     db_connection = sqlite3.connect(config.db_file)

#     db_comment_fields = set(['comment_id','docket_id','document_id','count'] \
#                                 + [underscore(f) for f in config.db_comment_fields])

#     db_document_fields = set(['document_id','docket_id','frdoc_number'] \
#                                 + [underscore(f) for f in config.db_document_fields])

#     def get_query_dict(query,params=None):

#         db_connection = sqlite3.connect(str(Path(config.db_dir) / 'regcomments.db'))
#         db_connection.row_factory = sqlite3.Row
#         db_cursor = db_connection.cursor()

#         return db_cursor.execute(query,params).fetchall()


#     def get_query_df(query,params=None):
#         return pd.read_sql_query(query,db_connection,params=params)


#     def get_comments_df(comment_ids=None,
#                         fields=['comment_id','docket_id','document_id','count']):

#         invalid_fields = sorted(set(fields) - db_comment_fields)
#         if invalid_fields:
#             raise ValueError(f'Cannot get invalid comment fields: {invalid_fields}')

#         if comment_ids is None:
#             query = f'''
#                     SELECT {', '.join(fields)}
#                     FROM comments
#                     '''
#             params = None

#         else:
#             query = f'''
#                     SELECT {', '.join(fields)}
#                     FROM comments
#                     WHERE comment_id IN ({','.join(['?']*len(comment_ids))})
#                     '''
#             params = [f"{c}" for c in comment_ids]

#         return get_query_df(query,params)


#     def get_documents_df(document_ids=None,
#                             fields=['document_id','docket_id','frdoc_number']):

#         invalid_fields = sorted(set(fields) - db_document_fields)
#         if invalid_fields:
#             raise ValueError(f'Cannot get invalid document fields: {invalid_fields}')

#         if document_ids is None:
#             query = f'''
#                     SELECT {', '.join(fields)}
#                     FROM documents
#                     '''
#             params = None

#         else:
#             query = f'''
#                     SELECT {', '.join(fields)}
#                     FROM documents
#                     WHERE document_id IN ({','.join(['?']*len(document_ids))})
#                     '''
#             params = [f"{c}" for c in document_ids]

#         return get_query_df(query,params)


#     def get_comment_paragraphs_df(comment_ids):
#         if isinstance(comment_ids, str):
#             comment_ids = [comment_ids]

#         query = f'''
#                 SELECT comment_id, attachment_number, paragraph_number, paragraph_label, comment_paragraphs.paragraph_id, text
#                 FROM comment_paragraphs
#                 INNER JOIN paragraphs
#                 ON comment_paragraphs.paragraph_id = paragraphs.paragraph_id
#                 WHERE comment_paragraphs.comment_id IN ({','.join(['?']*len(comment_ids))})
#                 '''

#         params = [f"{c}" for c in comment_ids]

#         return get_query_df(query,params)