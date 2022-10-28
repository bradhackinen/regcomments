import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, BadZipFile
from time import sleep
from requests import get, Timeout, ConnectionError
from tqdm import tqdm
from msgpack import loads

import regcomments.data.docket_archives as archives
import regcomments.config as config

_RETRY_TIME = 10
_MAX_RETRIES = 3


def download_content(doc_type,args):

    if doc_type.startswith('document'):
        doc_type = 'document'
        dir = Path(config.data_dir)/'regulations_gov'/'documents'
    elif doc_type.startswith('comment'):
        doc_type = 'comment'
        dir = Path(config.data_dir)/'regulations_gov'/'comments'
    else:
        raise ValueError(f'Unkown doc_type "{doc_type}"')

    n_existing = 0
    n_downloaded = 0
    n_failed = 0
    for docket_id in archives.list_dockets(dir/'details'):
        details_file = dir/'details'/f'{docket_id}.zip'
        content_file = dir/'content'/f'{docket_id}.zip'

        try:
            with ZipFile(details_file, 'r', ZIP_DEFLATED) as details_zip, \
                 ZipFile(content_file, 'a', ZIP_DEFLATED) as content_zip:

                existing = set(content_zip.namelist())
                download_list = []

                n_existing += len(existing)

                # Get file info for download
                for f in details_zip.namelist():
                    details = loads(details_zip.read(f))
                    id = f.rsplit('.',1)[0]

                    # Documents can have formats listed in the attributes
                    if 'fileFormats' in details['data']['attributes']:
                        file_formats = details['data']['attributes']['fileFormats']
                        if file_formats:   # file_formats can be None
                            for file_format in file_formats:
                                url = file_format['fileUrl']
                                format = file_format['format']
                                save_name = f'{id}-0.{format}'
                                if save_name not in existing:
                                    download_list.append({'url':url,'save_name':save_name})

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
                                    save_name = f'{id}-{order}.{format}'

                                    if save_name not in existing:
                                        download_list.append({'url':url,'save_name':save_name})

                for download in tqdm(download_list,desc=f'Downloading {doc_type} content for {docket_id}',delay=0.01):
                    sleep(config.api_delay)
                    for attempt in range(_MAX_RETRIES):
                        try:
                            response = get(download['url'], allow_redirects=True, timeout=12)
                            if response.status_code == 200:
                                content_zip.writestr(download['save_name'],response.content)
                                n_downloaded += 1
                                break
                            else:
                                print(f'Downloading {download["save_name"]} failed with status code {response.status_code}')
                                if response.status_code == 403:
                                    n_failed += 1
                                    break
                        except Timeout:
                            print(f'Downloading {download["save_name"]} timed out')

                        except ConnectionError:
                            print(f'Downloading {download["save_name"]} failed with ConnectionError')

                        print(f'Waiting {_RETRY_TIME} seconds to retry')
                        sleep(_RETRY_TIME)

                    else:
                        print(f'Download failed for {download}')
                        n_failed += 1

        except BadZipFile:
            # If a zipfile is currently being written by the details downloader,
            # it will raise a BadZipFile error. Skip docket and continue.
            print(f'BadZipFile: {docket_id}')

    print(f'Found {n_existing} existing {doc_type} content files')
    print(f'Downloaded {n_downloaded} {doc_type} content files ({n_failed} downloads failed)')


def main(args):
    if not args.skip_documents:
        download_content('documents',args)
    if not args.skip_comments:
        download_content('comments',args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # parser.add_argument('--documents',action='store_true',dest='documents')
    parser.add_argument('--skip_documents',action='store_true',dest='skip_documents')
    parser.add_argument('--skip_comments',action='store_true',dest='skip_comments')
    # parser.add_argument('--root_dir',type=str,default=str(Path(config.data_dir)/'regulations_gov'))

    args = parser.parse_args()

    main(args)
