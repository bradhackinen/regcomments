import os
import argparse
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
import pandas as pd

from regcomments.download.regulations_gov.api import API_request_handler
from regcomments.config import index_dir


def build_index(start_date,
                skip_dockets=False,
                skip_documents=False,
                skip_comments=False,
                rulemaking_only=False):
    try:
        datetime.strptime(start_date,'%Y-%m-%d %H:%M:%S')
    except:
        raise ValueError('start_date must be in %Y-%m-%d %H:%M:%S format')

    api = API_request_handler()

    docket_file = Path(index_dir)/'regulations_gov'/'dockets.csv'
    document_file = Path(index_dir)/'regulations_gov'/'documents.csv'
    comment_file = Path(index_dir)/'regulations_gov'/'comments.csv'

    """
    Step 0: Set up directories and index files
    """

    if not os.path.isdir(Path(index_dir)/'regulations_gov'):
        os.makedirs(Path(index_dir)/'regulations_gov')

    """
    Step 1: Identify dockets

    There are ~50k rulemaking dockets in total --> up to ~200 api calls
    """
    if not skip_dockets:

        if os.path.isfile(docket_file):
            dockets_df = pd.read_csv(docket_file)
            print(f'Found docket index containing {len(dockets_df)} dockets')
        else:
            dockets_df = pd.DataFrame()
            print(f'No existing docket index found')

        docket_params = {'filter[lastModifiedDate][ge]':start_date}

        if rulemaking_only:
            docket_params['filter[docketType]'] = 'Rulemaking'

        docket_results = list(api.search('dockets',docket_params,
                                pbar_desc='Getting regulations.gov dockets'))

        docket_info = [dict(docket_id=result['id'],**result['attributes'])
                                for result in docket_results]

        new_dockets_df = (pd.DataFrame(docket_info)
                            .drop(['highlightedContent'],axis=1)
                            .rename(columns={
                                            'lastModifiedDate':'last_modified',
                                            'agencyId':'agency_id',
                                            'objectId':'object_id',
                                            'docketType':'docket_type'
                                            })
                            .sort_values('last_modified')
                            .drop_duplicates(subset='docket_id',keep='last'))

        print(f'Found {len(new_dockets_df)} dockets modified since {start_date}')
        print(f'Appending result to {docket_file}')
        dockets_df = (pd.concat([dockets_df,new_dockets_df])
                        .sort_values('last_modified')
                        .drop_duplicates(subset='docket_id',keep='last'))

        dockets_df.to_csv(docket_file,index=False)
        print(f'Updated index contains {len(dockets_df)} dockets')

    else:
        dockets_df = pd.read_csv(docket_file)

    """
    Step 2: List all Notice, Proposal and Rule documents

    There are ~400k of these documents in total --> up to ~1,600 api calls
    """
    if not skip_documents:

        if os.path.isfile(document_file):
            documents_df = pd.read_csv(document_file)
            print(f'Found document index containing {len(documents_df)} documents')
        else:
            documents_df = pd.DataFrame()
            print(f'No existing document index found')

        document_info = []
        for document_type in ['Notice','Proposed Rule','Rule']:
            document_params = {
                                'filter[lastModifiedDate][ge]':start_date,
                                'filter[documentType]': document_type
                                }

            document_results = list(api.search('documents',document_params,
                                    pbar_desc=f'Getting {document_type}s'))

            document_info.extend([dict(document_id=result['id'],**result['attributes'])
                                    for result in document_results])

        new_documents_df = (pd.DataFrame(document_info) \
                            .drop(['highlightedContent','openForComment'],axis=1)
                            .rename(columns={
                                            'lastModifiedDate':'last_modified',
                                            'agencyId':'agency_id',
                                            'documentType':'document_type',
                                            'frDocNum':'fr_doc',
                                            'commentEndDate':'comment_end_date',
                                            'commentStartDate':'comment_start_date',
                                            'postedDate':'posted_date',
                                            'docketId':'docket_id',
                                            'objectId':'object_id',
                                            })
                            .sort_values('last_modified')
                            .drop_duplicates(subset='document_id',keep='last'))

        # # Repair missing docket ids by truncating document_id
        # no_docket = documents_df['docket_id'].isnull()
        # documents_df.loc[no_docket,'docket_id'] = [d.rsplit('-',1)[0] for d in documents_df.loc[no_docket,'document_id']]

        if rulemaking_only:
            # Keep only rulemaking documents
            rulemaking_dockets = set(dockets_df[dockets_df['docket_type'] == 'Rulemaking']['docket_id'])
            is_rulemaking = new_documents_df['docket_id'].isin(rulemaking_dockets)
            new_documents_df = new_documents_df[is_rulemaking]

            print(f'{len(new_documents_df)} in rulemaking dockets')

        print(f'Found {len(new_documents_df)} documents modified since {start_date}')
        print(f'Appending result to {document_file}')
        documents_df = (pd.concat([documents_df,new_documents_df])
                        .sort_values('last_modified')
                        .drop_duplicates(subset='document_id',keep='last'))

        documents_df.to_csv(document_file,index=False)
        print(f'Updated index contains {len(documents_df)} documents')

    else:
        documents_df = pd.read_csv(document_file)

    """
    Step 3: List all comments

    There are ~14M comments in total, and we need to search by document
        --> up to ~56-100k api calls
    """
    if not skip_comments:

        if os.path.isfile(comment_file):
            comments_df = pd.read_csv(comment_file)
            print(f'Found comment index containing {len(comments_df)} comments')
        else:
            comments_df = pd.DataFrame()
            print(f'No existing comment index found')

        comment_info = []
        docs = documents_df[['document_id','docket_id','object_id']].values
        for document_id,docket_id,object_id in tqdm(docs,desc='Searching documents for comments'):

            comment_params = {
                                'filter[lastModifiedDate][ge]':start_date,
                                'filter[commentOnId]':object_id,
                              }

            comment_results = list(api.search('comments',comment_params,
                                        pbar_desc=f'Getting comments on {document_id}'))

            comment_info.extend([dict(document_id=document_id,docket_id=docket_id,
                                    comment_id=result['id'],**result['attributes'])
                                    for result in comment_results])

        new_comments_df = (pd.DataFrame(comment_info)
                            .drop(['highlightedContent','documentType'],axis=1)
                            .rename(columns={
                                            'lastModifiedDate':'last_modified',
                                            'postedDate':'posted_date',
                                            'agencyId':'agency_id',
                                            'objectId':'object_id'
                                            })
                            .sort_values('last_modified')
                            .drop_duplicates(subset='comment_id',keep='last'))

        print(f'Found {len(new_comments_df)} comments modified since {start_date}')
        print(f'Appending result to {comment_file}')
        comments_df = (pd.concat([comments_df,new_comments_df])
                        .sort_values('last_modified')
                        .drop_duplicates(subset='comment_id',keep='last'))

        comments_df.to_csv(comment_file,index=False)
        print(f'Updated index contains {len(comments_df)} comments')



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--overwrite_all',action='store_true',dest='overwrite_all')
    parser.add_argument('--start_date',type=str,default='2024-01-05 00:00:00')
    parser.add_argument('--skip_dockets',action='store_true',dest='skip_dockets')
    parser.add_argument('--skip_documents',action='store_true',dest='skip_documents')
    parser.add_argument('--skip_comments',action='store_true',dest='skip_comments')
    parser.add_argument('--rulemaking_only',action='store_true',dest='rulemaking_only')

    args = parser.parse_args()

    build_index(
        args.start_date,
        args.skip_dockets,
        args.skip_documents,
        args.skip_comments,
        args.rulemaking_only)



# api._get_with_key()

# s = Session()
# s.mount('https://', HTTPAdapter(max_retries=Retry(total=5, backoff_factor=0.5)))

# url='https://api.regulations.gov/v4/comments'
# params={'filter[lastModifiedDate][ge]': '2022-01-01 00:00:00', 'filter[commentOnId]': '0900006480af4553', 'page[number]': 1, 'page[size]': 250, 'sort': 'lastModifiedDate', 'api_key': 'REMOVED'}


# response = s.get(url, params=params, timeout=api._TIMEOUT)


# try:
#     response = s.get(url, params=params, timeout=self._TIMEOUT)