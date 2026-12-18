from pathlib import Path
import argparse

from regcomments.download.regulations_gov import build_index, download_meta
from regcomments.download import download_content
from regcomments.text import parse_content, label_comment_paragraphs
from regcomments import build_db, config


def main(args):

    if not args.skip_index:
        # Build comment index
        build_index.build_index(
            args.start_date,
            args.skip_dockets,
            args.skip_documents,
            args.skip_comments,
            args.rulemaking_only)

    if not args.skip_meta:
        # Download missing comment details
        download_meta.main(args)

    if not args.skip_content:
        # Download missing content
        download_content.main(args)

    if not args.skip_parsing:
        # Parse unparsed content files
        parse_content.main(args)

    if not args.skip_paragraphs:
        # Extract and label comment paragraphs
        label_comment_paragraphs.main(args)

    if not args.skip_db:
        # Build database
        build_db.main(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--start_date',type=str,default='2000-01-01 00:00:00')
    parser.add_argument('--sources',type=str,nargs='*',default=['regulations_gov'])
    parser.add_argument('--doc_types',type=str,nargs='*',default=['documents','comments'])

    parser.add_argument('--skip_dockets',action='store_true',dest='skip_dockets')
    parser.add_argument('--skip_documents',action='store_true',dest='skip_documents')
    parser.add_argument('--skip_comments',action='store_true',dest='skip_comments')
    parser.add_argument('--rulemaking_only',action='store_true',dest='rulemaking_only')
    parser.add_argument('--skip_index',action='store_true',dest='skip_index')
    parser.add_argument('--skip_meta',action='store_true',dest='skip_meta')
    parser.add_argument('--skip_content',action='store_true',dest='skip_content')
    parser.add_argument('--skip_parsing',action='store_true',dest='skip_parsing')
    parser.add_argument('--skip_paragraphs',action='store_true',dest='skip_paragraphs')
    parser.add_argument('--skip_db',action='store_true',dest='skip_db')

    parser.add_argument('--replace_parsed',action='store_true',dest='replace_parsed')
    parser.add_argument('--retry_failed',action='store_true',dest='retry_failed')
    parser.add_argument('--verbose',action='store_true',dest='verbose')

    parser.add_argument('--replace_paragraphs',action='store_true',dest='replace_paragraphs')
    parser.add_argument('--overwrite_db',action='store_true',dest='overwrite_all')

    args = parser.parse_args()

    main(args)
