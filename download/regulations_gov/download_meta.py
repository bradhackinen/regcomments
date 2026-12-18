import os
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import pandas as pd
from tqdm import tqdm
from msgpack import dumps
from requests import ConnectionError
from regcomments.download.regulations_gov.api import API_request_handler
import regcomments.data.docket_archives as archives
import regcomments.config as config

def download_meta(doc_type):
    """
    Download metadata for comments or documents in index (args.index_file)
    """
    if doc_type == 'document':
        meta_dir = Path(config.meta_dir)/'regulations_gov'/'documents'
        if not os.path.isdir(meta_dir):
            os.makedirs(meta_dir)
        content_dir = Path(config.content_dir)/'regulations_gov'/'documents'
        if not os.path.isdir(content_dir):
            os.makedirs(content_dir)
        id_col = 'document_id'
    elif doc_type == 'comment':
        meta_dir = Path(config.meta_dir)/'regulations_gov'/'comments'
        if not os.path.isdir(meta_dir):
            os.makedirs(meta_dir)
        content_dir = Path(config.content_dir)/'regulations_gov'/'comments'
        if not os.path.isdir(content_dir):
            os.makedirs(content_dir)
        id_col = 'comment_id'
    else:
        raise ValueError(f'doc_type must be either "document" or "comment"')

    api = API_request_handler()

    index_file = Path(config.index_dir)/'regulations_gov'/f'{doc_type}s.csv'

    print(f'Loading {doc_type} index {index_file}')
    index_df = pd.read_csv(index_file,usecols=[id_col,'agency_id','docket_id'])

    # Some documents have no docket. Assign them to a common agency-level folder.
    index_df['docket_id'] = [d if pd.notnull(d) else f'_{a}' for a,d in index_df[['agency_id','docket_id']].values]

    print('Scanning existing files')
    existing = {f.split('.')[0] for d,f in archives.iter_docket_files(meta_dir,content=False)}

    index_df['exists'] = index_df[id_col].isin(existing)

    remaining_df = index_df[~index_df['exists']]

    # Skip temporary dockets
    remaining_df = remaining_df[~remaining_df['docket_id'].str.contains('_FRDOC_0001')]    

    print(f"Found metadata for {index_df['exists'].sum()}/{len(index_df)} ({100*index_df['exists'].sum()/len(index_df):.1f}%) {doc_type}s in the index")
    print(f'Downloading {len(remaining_df)} missing metadata files')

    with tqdm(desc='Total progress',total=len(remaining_df)) as pbar:
        # Randomize docket order so that incompletely downloaded data represents a random sample
        dockets = list(remaining_df[['docket_id']].drop_duplicates().sample(frac=1)['docket_id'])
        for docket_id in dockets:
            ids = set(remaining_df[remaining_df['docket_id'] == docket_id][id_col])

            docket_meta_file = meta_dir/f'{docket_id}.zip'
            docket_content_file = content_dir/f'{docket_id}.zip'

            for f in docket_meta_file,docket_content_file:
                if not os.path.isdir(os.path.dirname(f)):
                    os.makedirs(os.path.dirname(f))

            with ZipFile(docket_meta_file, 'a', ZIP_DEFLATED) as meta_zip, \
                 ZipFile(docket_content_file, 'a', ZIP_DEFLATED) as content_zip:

                for i in tqdm(ids,desc=f'Getting {docket_id} {doc_type}s',delay=0.01):

                    # Download the document meta
                    try:
                        meta = api.get(doc_type,i)
                    except ConnectionError as e:
                        print(e)
                        pbar.update()
                        continue

                    # Drop some redundant fields
                    del meta['data']['links']
                    del meta['data']['type']
                    del meta['data']['relationships']

                    # Drop None values from attributes (there are a lot of these)
                    meta['data']['attributes'] = {k:v for k,v in meta['data']['attributes'].items() if v is not None}

                    # Separate the comment text from the rest of the meta
                    comment_text = meta['data']['attributes'].pop('comment','')

                    # Save meta in msgpack format
                    meta_file = f'{i}.msgpack'
                    meta_bytes = dumps(meta)
                    if meta_file not in meta_zip.namelist():
                        meta_zip.writestr(meta_file,meta_bytes)
                    else:
                        print(f'Warning: Downloaded existing metadata file {meta_file}')

                    # Save comment text as "-0" (attachments will be numbered "-1","-2","-3", and so on)
                    if comment_text:
                        text_file = f'{i}-0.txt'
                        if text_file not in content_zip.namelist():
                            content_zip.writestr(text_file,comment_text)
                        else:
                            print(f'Warning: Attempted to save existing comment text file {text_file}')

                    pbar.update()


def main(args):
    if not args.skip_documents:
        download_meta('document')
    if not args.skip_comments:
        download_meta('comment')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--skip_documents',action='store_true',dest='skip_documents')
    parser.add_argument('--skip_comments',action='store_true',dest='skip_comments')

    args = parser.parse_args()

    main(args)