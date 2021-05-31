"""
The script builds corpus files for each docket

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

import vminhash

import regcomments.data.docket_archives as archives
import regcomments.config as config
from regcomments.text.utilities import fingerprint, paragraphs_html_to_df




jaccard_threshold = 0.9
#
# def df_to_string(df,**kwargs):
#     buffer = StringIO()
#     df.to_csv(**kwargs)
#     return buffer.getvalue()
#
# def df_from_string(s,**kwargs):
#     buffer = StringIO(s)
#     return pd.read_csv(buffer,**kwargs)

# def standardize_whitespace(text):
#     text = re.sub(r'\s+',' ',text)

def main(args):

    if args.documents:
        dir = Path(args.root_dir)/'documents'
    else:
        dir = Path(args.root_dir)/'comments'

    if args.test:
        dir = Path(config.project_dir)/'test'/'text_extraction'

    os.makedirs(dir/'corpus', exist_ok=True)

    n_existing = 0
    n_compiled = 0
    n_failed = 0
    for docket_id in tqdm(archives.list_dockets(dir/'paragraphs'),desc='Building'):
        paragraphs_file = dir/'paragraphs'/f'{docket_id}.zip'
        docket_dir = dir/'corpus'/docket_id

        if args.overwrite:
            if os.path.isdir(docket_dir):
                shutil.rmtree(docket_dir)

        # Skip this docket if corpus files already exist
        if os.path.isdir(docket_dir) \
                and os.path.isfile(docket_dir/'index.csv') \
                and os.path.isfile(docket_dir/'text.txt'):
            n_existing += 1
            continue

        os.makedirs(docket_dir, exist_ok=True)

        try:
            with ZipFile(paragraphs_file, 'r', ZIP_DEFLATED) as paragraphs_zip:

                # Load body paragraphs
                body_dfs = []
                for f in paragraphs_zip.namelist():
                    paragraphs_html = paragraphs_zip.read(f)
                    paragraphs_df = paragraphs_html_to_df(paragraphs_html)

                    body_df = paragraphs_df[paragraphs_df['label'] == 'body'][['text']].copy()

                    body_df['text'] = [re.sub(r'\s+',' ',s) for s in body_df['text']]

                    body_df = body_df.drop_duplicates()

                    body_df['comment_id'] = f.rsplit('-',1)[0]

                    body_dfs.append(body_df)

                corpus_df = pd.concat(body_dfs)

                # Identify unique paragraphs
                fingerprints = [fingerprint(text) for text in corpus_df['text']]
                corpus_df['group'] = vminhash.jaccard_cluster(fingerprints,threshold=jaccard_threshold)
                grouper = corpus_df.groupby('group')
                corpus_df['par_id'] = grouper.ngroup()

                # Build index to unique paragraphs
                index_df = corpus_df[['comment_id','par_id']]

                # Concatenate unique paragraphs
                corpus = '\n'.join(grouper['text'].first())

                # Save files
                index_df.to_csv(docket_dir/'index.csv',index=False)

                with open(docket_dir/'corpus.txt','w') as f:
                    f.write(corpus)

                n_compiled += 1

        except BadZipFile:
            # If a zipfile is currently being written by the content downloader,
            # it will raise a BadZipFile error. Skip docket and continue.
            print(f'BadZipFile: {docket_id}')
            n_failed = 0

    print(f'Found corpus files for {n_existing} dockets')
    print(f'Created corpus files for {n_compiled} new dockets ({n_failed} failed)')


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--test',action='store_true',dest='test')
    parser.add_argument('--overwrite',action='store_true',dest='overwrite')
    parser.add_argument('--documents',action='store_true',dest='documents')
    parser.add_argument('--root_dir',type=str,default=str(Path(config.data_dir)/'regulations_gov'))

    args = parser.parse_args()

    main(args)

# else:
#     # Test code for interactive debugging
#     docket_id = 'format_sample'
#     # docket_id = 'SSA-2008-0015'
#     # content_id = 'SSA-2008-0015-0005-0'
#     content_id = 'DOT-OST-1998-4043-0068-1'
#     # content_id = 'CMS-2015-0033-0418-1'
#
#     dir = Path(config.project_dir)/'test'/'text_extraction'
#     paragraphs_file = dir/'paragraphs'/f'{docket_id}.zip'
#
#     with ZipFile(paragraphs_file, 'r', ZIP_DEFLATED) as parsed_zip:
#         paragraphs_html = parsed_zip.read(f'{content_id}.html')
#         paragraphs_df = paragraphs_html_to_df(paragraphs_html)
#
#         body_df = paragraphs_df[paragraphs_df['label'] == 'body'][['text']].copy()
#
#         body_df['text'] = [re.sub(r'\s+',' ',s) for s in body_df['text']]
#
#         body_df = body_df.drop_duplicates()
#
#         body_df['comment_id'] = content_id.rsplit('-',1)[0]
#
#
# corpus_df['group'].nunique()
#
#
# corpus_df[corpus_df['group']==0]
