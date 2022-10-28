"""
This script parses raw comment content files using the tika parser
(tike parser version 1.26, with Tesseract installed to support OCR)
"""

import os
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, BadZipFile
from tqdm import tqdm
from concurrent.futures import as_completed
from requests_futures.sessions import FuturesSession
import subprocess
from contextlib import contextmanager
from time import sleep
import pandas as pd

import regcomments.data.docket_archives as archives
import regcomments.config as config
from regcomments.text.utilities import get_raw_pages, mean_log_likelihood


@contextmanager
def tika_handler(port=config.tika_server_port,start_time=3,verbose=False):
    try:
        print(f'Starting tika server on port {port}')
        tika_args = ['java','-jar',config.tika_server_jar,f'--port={port}']
        if verbose:
            tika_process = subprocess.Popen(tika_args)
        else:
            tika_process = subprocess.Popen(tika_args,stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT)
        tika_url = f'http://localhost:{port}'
        sleep(start_time)
        yield tika_url

    finally:
        print(f'Shutting down tika server on port {port}')
        tika_process.kill()


def score_extracted(content_html,min_parse_score,min_line_len=40):

    lines = [line for page in get_raw_pages(content_html) for line in page.split('\n') if len(line) > min_line_len]

    if not lines:
        raise Exception(f'No lines with len > {min_line_len} chars')

    # Verify that some alphabetic characters have been extracted
    lines_df = pd.DataFrame(lines,columns=['text'])

    lines_df['text_len'] = lines_df['text'].str.len()
    lines_df['likelihood'] = lines_df['text'].apply(mean_log_likelihood)

    # Drop the most exteme lines (some comments have one or two very low scoring lines)
    lines_df = lines_df[lines_df['likelihood'] >= lines_df['likelihood'].quantile(0.1)]

    if not len(lines_df):
        raise Exception('No lines with mean log likelihood > -7')

    # Compute weighted mean of likelihood (approximates scoring over whole document)
    score = (lines_df['likelihood'] * lines_df['text_len']).sum()/lines_df['text_len'].sum()

    if score < min_parse_score:
        raise Exception(f'Quality score {score:.1f} < {min_parse_score}')

    return score


def main(args):

    for doctype in ['comments','documents']:
        if doctype == 'comments' and args.skip_comments:
            continue
        elif doctype == 'documents' and args.skip_documents:
            continue

        dir = Path(config.data_dir)/'regulations_gov'/doctype

        if args.__dict__.get('test',False) and (doctype == 'comments'):
            dir = Path(config.project_dir)/'test'/'text_extraction'

        print(f'\nParsing content for {doctype} in {dir}')

        os.makedirs(dir/'parsed', exist_ok=True)

        failure_log = dir/'parsed_failed.txt'

        n_tika = config.tika_n_workers
        format_order = {format:i for i,format in enumerate(config.format_priority)}

        if not args.retry_failed and os.path.isfile(failure_log):
            with open(failure_log,'r') as f:
                previously_failed = {line.split(' ',1)[0] for line in f.readlines()}
                print(f'Found {len(previously_failed)} previously failed content files in {failure_log} (these will be skipped)')
        else:
            previously_failed = set()

        n_existing = 0
        n_parsed = 0
        n_failed = 0
        with tika_handler(verbose=args.verbose) as tika_url:
            for docket_id in tqdm(archives.list_dockets(dir/'content'),desc='searching for unparsed content'):
                content_file = dir/'content'/f'{docket_id}.zip'
                parsed_file = dir/'parsed'/f'{docket_id}.zip'

                if args.replace_parsed:
                    if os.path.isfile(parsed_file):
                        os.remove(parsed_file)

                try:
                    with ZipFile(content_file, 'r', ZIP_DEFLATED) as content_zip, \
                            ZipFile(parsed_file, 'a', ZIP_DEFLATED) as parsed_zip:

                        # Only parse the "best" file format, as determined by config.format_priority

                        """
                        Parse one file format per content_id
                        """
                        # Identify formats associated with each content_id
                        content_formats = {f.rsplit('.',1)[0]:[] for f in content_zip.namelist()}
                        for f in content_zip.namelist():
                            content_formats[f.rsplit('.',1)[0]].append(f.rsplit('.',1)[1])

                        # Filter out undesirable formats
                        content_formats = {id:[format for format in formats if format in format_order]
                                            for id,formats in content_formats.items()}

                        # Drop content with no desirable format
                        content_formats = {k:v for k,v in content_formats.items() if v}

                        # Sort formats into preferred order
                        content_formats = {id:sorted(formats,key=lambda k: format_order[k])
                                            for id,formats in content_formats.items()}

                        # Identify content_ids that have already been parsed
                        existing = {f.rsplit('.',1)[0] for f in parsed_zip.namelist()}
                        n_existing += len(existing)

                        # Identify remaining content_ids
                        # to_skip = existing | previously_failed
                        remaining = sorted(set(content_formats.keys()) - existing - previously_failed)

                        # if 'EPA-HQ-OAR-2014-0827-0971-1' in remaining:
                        #     remaining = ['EPA-HQ-OAR-2014-0827-0971-1','FWS-R9-MB-2008-0032-0071-1']
                        # else:
                        #     remaining = []

                        with FuturesSession() as session:
                            """
                            Parse content asynchronusly:
                            -Start by loading n_tika jobs
                            -Then, as jobs are completed:
                                - Save result
                                - Add next job (if any remaining)
                                - If parsing fails, attempt the next file type for that content_id
                            """
                            futures = []

                            def start_parsing_format(id,format,pdf_ocr=False):

                                tika_headers = {'X-Tika-OCRpageSeparator':'__page_separator__',
                                                'X-Tika-PDFextractInlineImages':'false'}
                                if pdf_ocr:
                                    tika_headers['X-Tika-PDFOcrStrategy'] = 'ocr_only'
                                else:
                                    tika_headers['X-Tika-PDFOcrStrategy'] = 'no_ocr'

                                data = content_zip.read(f'{id}.{format}')

                                if id.endswith('0') and format == 'txt':
                                    """
                                    These files are actually snippets of html.
                                    Tika will parse them correctly if we wrap the content in an html tag
                                    """
                                    data = b'<html>'+data + b'</html>'

                                if format == 'pdf' and not pdf_ocr:
                                    '''
                                    Set a different min score for non-ocr'ed pdfs so
                                    that we can trigger OCR if the score is not great
                                    '''
                                    min_parse_score = config.ocr_pdf_score

                                elif format == 'htm' and id.startswith('CMS'):
                                    '''
                                    CMS html comments have a special format that
                                    includes headers and other info at the top.
                                    Skip quality verification.
                                    '''
                                    min_parse_score = 0

                                else:
                                    min_parse_score = config.min_parse_score

                                future = session.put(tika_url+'/rmeta/html',data=data,
                                                     timeout=config.tika_timeout,headers=tika_headers)

                                future.id = id
                                future.format = format
                                future.pdf_ocr = pdf_ocr
                                future.min_parse_score = min_parse_score

                                futures.append(future)

                                return future

                            def finish_parsing_format(future):
                                response = future.result()

                                if response.status_code != 200:
                                    raise Exception(f'Status code {response.status_code}')

                                parsed = response.json()[0]
                                content_html = parsed['X-TIKA:content']

                                if future.min_parse_score < 0:
                                    # Check char bigram score
                                    score_extracted(content_html,future.min_parse_score)

                                return content_html

                            with tqdm(total=len(remaining),desc=f'Parsing {docket_id}',delay=0.01) as pbar:

                                # Start initial jobs
                                for i in range(min(n_tika,len(remaining))):
                                    id = remaining.pop(0)
                                    format = content_formats[id].pop(0)
                                    start_parsing_format(id,format)

                                # Continue parsing as jobs are completed
                                while remaining or futures:
                                    future = next(as_completed(futures))
                                    id = future.id

                                    try:
                                        content_html = finish_parsing_format(future)

                                        if id+'.html' not in parsed_zip.namelist():  # Double check file doesn't already exist
                                            parsed_zip.writestr(id+'.html',content_html)
                                            n_parsed += 1
                                        else:
                                            n_existing += 1

                                        pbar.update()

                                    except Exception as e:

                                        if future.format == 'pdf' and not future.pdf_ocr:
                                            # Try PDF again, this time with OCR!
                                            print(f'Retrying {id} with OCR ({e})')
                                            start_parsing_format(id,'pdf',pdf_ocr=True)

                                        elif content_formats[id]:
                                            # Attempt parsing the next format
                                            format = content_formats[id].pop(0)
                                            start_parsing_format(id,format)

                                        else:
                                            print(f'Parsing {id} failed ({e})')

                                            # Record failure in the log
                                            with open(failure_log,'a') as f:
                                                f.write(f'\n{id} {e}')

                                            n_failed += 1
                                            pbar.update()

                                    futures.remove(future)

                                    # Start a new job
                                    if remaining and len(futures) < n_tika:
                                        id = remaining.pop(0)
                                        format = content_formats[id].pop(0)
                                        start_parsing_format(id,format)

                except BadZipFile:
                    # If a zipfile is currently being written by the content downloader,
                    # it will raise a BadZipFile error. Skip docket and continue.
                    print(f'BadZipFile: {docket_id}')

        print(f'Found {n_existing} existing content files')
        print(f'Parsed {n_parsed} new content files ({n_failed} failed)')


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--test',action='store_true',dest='test')
    parser.add_argument('--verbose',action='store_true',dest='verbose')
    parser.add_argument('--replace_parsed',action='store_true',dest='replace_parsed')
    parser.add_argument('--retry_failed',action='store_true',dest='retry_failed')
    parser.add_argument('--skip_documents',action='store_true',dest='skip_documents')
    parser.add_argument('--skip_comments',action='store_true',dest='skip_comments')

    args = parser.parse_args()

    main(args)


# len(alpha_chars('see attached comment from BP'))



                        # with tqdm(total=len(remaining),desc=f'Parsing {docket_id}',delay=0.01) as pbar:
                        #
                        #     # Start initial jobs
                        #     for i in range(min(n_tika,len(remaining))):
                        #         id = remaining.pop(0)
                        #         format = content_formats[id].pop(0)
                        #         start_parsing_format(id,format)
                        #
                        #     # Continue parsing as jobs are completed
                        #     while remaining or futures:
                        #         future = next(as_completed(futures))
                        #         id = future.id
                        #
                        #         try:
                        #             response = future.result()
                        #
                        #             if response.status_code != 200:
                        #                 raise Exception(f'Status code {response.status_code}')
                        #
                        #             parsed = response.json()[0]
                        #             content_html = parsed['X-TIKA:content']
                        #
                        #             if format == 'htm' and id.startswith('CMS'):
                        #                 """
                        #                 CMS html comments have a special format that
                        #                 includes headers and other info at the top.
                        #                 Skip quality verification.
                        #                 """
                        #                 pass
                        #
                        #             else:
                        #
                        #                 score = score_extracted(content_html)
                        #
                        #                 # print(f'{id}.{future.format} quality score: {score:.1f} ')
                        #                 if score < -7:
                        #                     raise Exception(f'Quality score {score:.1f} < -7')
                        #
                        #                 elif score < -6 and future.format == 'pdf' and not future.pdf_ocr:
                        #                     # Raise an error when embedded pdf text has a low score so that it gets OCRed (below)
                        #                     raise Exception(f'Quality score {score:.1f} < -6 on pdf')
                        #
                        #             if id+'.html' not in parsed_zip.namelist():  # Double check file doesn't already exist
                        #                 parsed_zip.writestr(id+'.html',content_html)
                        #                 n_parsed += 1
                        #             else:
                        #                 n_existing += 1
                        #
                        #             pbar.update()
                        #
                        #         except Exception as e:
                        #
                        #             if future.format == 'pdf' and not future.pdf_ocr:
                        #                 # Try PDF again, this time with OCR!
                        #                 print(f'Retrying {id} with OCR ({e})')
                        #                 start_parsing_format(id,'pdf',pdf_ocr=True)
                        #
                        #             elif content_formats[id]:
                        #                 # Attempt parsing the next format
                        #                 format = content_formats[id].pop(0)
                        #                 start_parsing_format(id,format)
                        #
                        #             else:
                        #                 print(f'Parsing {id} failed ({e})')
                        #                 n_failed += 1
                        #                 pbar.update()
                        #
                        #         futures.remove(future)
                        #
                        #         # Start a new job
                        #         if remaining and len(futures) < n_tika:
                        #             id = remaining.pop(0)
                        #             format = content_formats[id].pop(0)
                        #             start_parsing_format(id,format)
