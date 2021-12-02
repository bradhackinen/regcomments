import os
import argparse
from pathlib import Path
from msgpack import loads
import pandas as pd

import regcomments.data.docket_archives as archives
import regcomments.config as config


"""
Work in progress. Intended to create index files listing content (file formats
and attachments) for all documents.

May not be necessary?

"""

def main(args):
    if args.documents:
        doc_type = 'document'
        id_col = 'document_id'
    else:
        doc_type = 'comment'
        id_col = 'comment_id'

    for source_folder in ['regulations_gov']:

        index_file = Path(config.data_dir)/source_folder/f'{doc_type}_index.csv'
        dir = Path(config.data_dir)/source_folder/f'{doc_type}s'

        print(f'Loading {source_folder} {doc_type} index {index_file}')
        index_df = pd.read_csv(index_file,usecols=[id_col,'docket_id'])

        print(f'Index has {index_df[id_col].nunique()} ids')

        print(f'\nScanning {source_folder} {doc_type} details files')
        details = {f.split('.')[0] for d,f in archives.iter_docket_files(dir/'details',content=False)}
        # existing = {f.split('.')[0] for d in archives.list_dockets(dir/'details') for f in archives.list_docket_files(dir/'details',d)}

        index_df['has_details'] = index_df[id_col].isin(details)

        print(f"Found details for {index_df['has_details'].sum()}/{len(index_df)} ({100*index_df['has_details'].sum()/len(index_df):.1f}%) {doc_type}s in the {source_folder} index")

        content_details = []
        for docket_id,f,details_bytes in archives.iter_docket_files(dir/'details'):
            details = loads(details_bytes)

            id = f.rsplit('.',1)[0]

            # Documents can have formats listed in the attributes
            if 'fileFormats' in details['data']['attributes']:
                file_formats = details['data']['attributes']['fileFormats']
                if file_formats:   # file_formats can be None
                    for file_format in file_formats:
                        url = file_format['fileUrl']
                        format = file_format['format']
                        content_id = f'{id}-0'
                        content_details.append({'docket_id':docket_id,'id':id,'content_id':content_id,'url':url})

            # Attachments are located under optional "included" field
            if 'included' in details:
                for included in details['included']:
                    order = included['attributes']['docOrder']
                    assert order > 0
                    file_formats = included['attributes']['fileFormats']
                    if file_formats:   # file_formats can be None
                        for file_format in file_formats:
                            url = file_format['fileUrl']
                            format = file_format['format']
                            content_id = f'{id}-{order}'
                            # file_name = f'{id}-{order}.{format}'
                            content_details.append({'docket_id':docket_id,'id':id,'content_id':content_id,'format':format,'url':url})

        content_df = pd.DataFrame(content_details)

        folders = ['content','parsed','paragraphs']
        for folder in folders:
            files = []
            if os.path.isdir(dir/folder):
                for docket_id,f in archives.iter_docket_files(dir/folder,content=False):
                    files.append({'docket_id':docket_id,'content_id':f.split('.')[0]})

                files_df = pd.DataFrame(files)
                files_df[folder] = True

                content_df = pd.merge(content_df,files_df,'left',on=['docket_id','content_id'])
                content_df[folder] = content_df[folder].fillna(False)

            else:
                content_df[folder] = False

        print(f'\nFraction of {doc_type} content files found in {source_folder}:')
        print(content_df[folders].mean())

        print(f'\nFraction of {doc_type} ids with all files in {source_folder}:')
        print(content_df.groupby('id')[folders].min().mean())

        print(f'\nFraction of {doc_type} ids with any files in {source_folder}:')
        print(content_df.groupby('id')[folders].max().mean())


    # if args.documents:
    #     save_file = 'document_content_index.csv'
    # else:
    #     save_file = 'comment_content_index.csv'
    #
    # content_df.to_csv(Path(config.data_dir)/save_file,index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--documents',action='store_true',dest='documents')

    args = parser.parse_args()

    main(args)
