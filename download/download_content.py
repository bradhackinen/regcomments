import os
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


def download_content(source,doc_type):

    meta_dir = Path(config.meta_dir)/source/doc_type
    content_dir = Path(config.content_dir)/source/doc_type

    if not os.path.exists(content_dir):
        os.makedirs(content_dir)

    n_existing = 0
    n_downloaded = 0
    n_failed = 0
    for docket_id in tqdm(archives.list_dockets(meta_dir),
                          desc=f'Downloading {source} {doc_type}',smoothing=0.01):
        
        meta_file = meta_dir/f'{docket_id}.zip'
        content_file = content_dir/f'{docket_id}.zip'

        # break

        try:
            with ZipFile(meta_file, 'r', ZIP_DEFLATED) as meta_zip, \
                 ZipFile(content_file, 'a', ZIP_DEFLATED) as content_zip:

                existing = set(content_zip.namelist())
                download_list = []

                n_existing += len(existing)

                # Get file info for download
                for f in meta_zip.namelist():
                    meta = loads(meta_zip.read(f))
                    id = f.rsplit('.',1)[0]

                    # Documents can have formats listed in the attributes
                    if 'fileFormats' in meta['data']['attributes']:
                        file_formats = meta['data']['attributes']['fileFormats']
                        if file_formats:   # file_formats can be None
                            for file_format in file_formats:
                                url = file_format['fileUrl']
                                format = file_format['format']
                                save_name = f'{id}-0.{format}'
                                if save_name not in existing:
                                    download_list.append({'url':url,'save_name':save_name})

                    # Attachments are located under optional "included" field
                    if 'included' in meta:
                        for included in meta['included']:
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

                for download in tqdm(download_list,desc=docket_id,delay=0.01):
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
            # If a zipfile is currently being written by the meta downloader,
            # it will raise a BadZipFile error. Skip docket and continue.
            print(f'BadZipFile: {docket_id}')

    print(f'Found {n_existing} existing {doc_type} content files')
    print(f'Downloaded {n_downloaded} {doc_type} content files ({n_failed} downloads failed)')


def main(args):
    for source in args.sources:
        for doc_type in args.doc_types:
            download_content(source,doc_type)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--doc_types',type=str,nargs='*',default=['comments','documents'])
    parser.add_argument('--sources',type=str,nargs='*',default=['regulations_gov','sec'])

    args = parser.parse_args()

    main(args)
