import os
import argparse
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
import pandas as pd
# from inflection import underscore

from regcomments.download.regulations_gov.api import API_request_handler
import regcomments.config as config


def main(args):
    try:
        datetime.strptime(args.start_date,'%Y-%m-%d %H:%M:%S')
    except:
        raise ValueError('args.start_date must be in %Y-%m-%d %H:%M:%S format')

    api = API_request_handler()

    dir = Path(args.dir)

    docket_file = dir/'docket_index.csv'
    document_file = dir/'document_index.csv'
    comment_file = dir/'comment_index.csv'

    """
    Step 0: Set up directories and index files
    """
    if not os.path.isdir(dir):
        os.makedirs(dir)

    """
    Step 1: Identify dockets

    There are ~50k rulemaking dockets in total --> ~200 api calls
    """
    if not args.skip_dockets:
        docket_params = {'filter[lastModifiedDate][ge]':args.start_date}

        if args.rulemaking_only:
            docket_params['filter[docketType]'] = 'Rulemaking'

        docket_results = list(api.search('dockets',docket_params,
                                            pbar_desc='Getting regulations.gov dockets'))

        docket_info = [dict(docket_id=result['id'],**result['attributes'])
                            for result in docket_results]

        dockets_df = pd.DataFrame(docket_info) \
                            .drop(['highlightedContent'],axis=1) \
                            .rename(columns={
                                            'lastModifiedDate':'last_modified',
                                            'agencyId':'agency_id',
                                            'objectId':'object_id',
                                            'docketType':'docket_type'
                                            }) \
                            .sort_values('last_modified') \
                            .drop_duplicates(subset='docket_id',keep='last')

        print(f'Found {len(dockets_df)} unique rulemaking dockets')
        print(f'Saving results as {docket_file}')
        dockets_df.to_csv(docket_file,index=False)

    else:
        dockets_df = pd.read_csv(docket_file)

    """
    Step 2: List all Notice, Proposal and Rule documents

    There are ~400k of these documents in total --> ~1,600 api calls
    """
    if not args.skip_documents:
        document_info = []
        for document_type in ['Notice','Proposed Rule','Rule']:
            document_params = {
                                'filter[lastModifiedDate][ge]':args.start_date,
                                'filter[documentType]': document_type
                                }

            document_results = list(api.search('documents',document_params,
                                                pbar_desc=f'Getting {document_type}s'))

            document_info.extend([dict(document_id=result['id'],**result['attributes'])
                                    for result in document_results])

        documents_df = pd.DataFrame(document_info) \
                            .drop(['highlightedContent','openForComment'],axis=1) \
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
                                            }) \
                            .sort_values('last_modified') \
                            .drop_duplicates(subset='document_id',keep='last')

        # # Repair missing docket ids by truncating document_id
        # no_docket = documents_df['docket_id'].isnull()
        # documents_df.loc[no_docket,'docket_id'] = [d.rsplit('-',1)[0] for d in documents_df.loc[no_docket,'document_id']]

        print(f'Found {len(documents_df)} unique documents')

        if args.rulemaking_only:
            # Keep only rulemaking documents
            rulemaking_dockets = set(dockets_df[dockets_df['docket_type'] == 'Rulemaking']['docket_id'])
            is_rulemaking = documents_df['docket_id'].isin(rulemaking_dockets)
            documents_df = documents_df[is_rulemaking]

            print(f'{len(documents_df)} in rulemaking dockets')

        print(f'Saving document index as {document_file}')
        documents_df.to_csv(document_file,index=False)

    else:
        documents_df = pd.read_csv(document_file)

    """
    Step 3: List all comments

    There are ~14M comments in total, and we need to search by document
        --> ~56-100k api calls
    """
    if not args.skip_comments:
        comment_info = []
        docs = documents_df[['document_id','docket_id','object_id']].values
        for document_id,docket_id,object_id in tqdm(docs,desc='Searching documents for comments'):

            comment_params = {
                                'filter[lastModifiedDate][ge]':args.start_date,
                                'filter[commentOnId]':object_id,
                              }

            comment_results = list(api.search('comments',comment_params,
                                        pbar_desc=f'Getting comments on {document_id}'))

            comment_info.extend([dict(document_id=document_id,docket_id=docket_id,
                                    comment_id=result['id'],**result['attributes'])
                                    for result in comment_results])

        comments_df = pd.DataFrame(comment_info) \
                            .drop(['highlightedContent','documentType'],axis=1) \
                            .rename(columns={
                                            'lastModifiedDate':'last_modified',
                                            'postedDate':'posted_date',
                                            'agencyId':'agency_id',
                                            'objectId':'object_id'
                                            }) \
                            .sort_values('last_modified') \
                            .drop_duplicates(subset='comment_id',keep='last')

        print(f'Found {len(comments_df)} comments on indexed documents')

        print(f'Updating {comment_file}')
        # Update existing document index with new results
        if os.path.isfile(comment_file):
            comments_df = pd.read_csv(comment_file) \
                        .append(comments_df)
        else:
            comments_df = comments_df

        comments_df = comments_df.sort_values('last_modified') \
                    .drop_duplicates(subset='comment_id',keep='last')

        comments_df.to_csv(comment_file,index=False)

        print(f'Final comment index contains {len(comments_df)} comments')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--dir',type=str,default=str(Path(config.data_dir)/'regulations_gov'))
    parser.add_argument('--start_date',type=str,default='2000-01-01 00:00:00')
    parser.add_argument('--skip_dockets',action='store_true',dest='skip_dockets')
    parser.add_argument('--skip_documents',action='store_true',dest='skip_documents')
    parser.add_argument('--skip_comments',action='store_true',dest='skip_comments')
    parser.add_argument('--rulemaking_only',action='store_true',dest='rulemaking_only')

    args = parser.parse_args()

    main(args)
