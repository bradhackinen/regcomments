from pathlib import Path
import argparse

from regcomments.download.regulations_gov import build_index, download_details, download_content
from regcomments.text import parse_content, label_comment_paragraphs
from regcomments import build_db, config


def main(args):

    if not args.skip_index:
        # Build comment index
        build_index.main(args)

    if not args.skip_details:
        # Download missing comment details
        download_details.main(args)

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

    parser.add_argument('--dir',type=str,default=str(Path(config.data_dir)/'regulations_gov'))
    parser.add_argument('--start_date',type=str,default='2000-01-01 00:00:00')

    parser.add_argument('--skip_dockets',action='store_true',dest='skip_dockets')
    parser.add_argument('--skip_documents',action='store_true',dest='skip_documents')
    parser.add_argument('--skip_comments',action='store_true',dest='skip_comments')
    parser.add_argument('--rulemaking_only',action='store_true',dest='rulemaking_only')
    parser.add_argument('--skip_index',action='store_true',dest='skip_index')
    parser.add_argument('--skip_details',action='store_true',dest='skip_details')
    parser.add_argument('--skip_content',action='store_true',dest='skip_content')
    parser.add_argument('--skip_parsing',action='store_true',dest='skip_parsing')
    parser.add_argument('--skip_paragraphs',action='store_true',dest='skip_paragraphs')
    parser.add_argument('--skip_db',action='store_true',dest='skip_db')

    parser.add_argument('--replace_parsed',action='store_true',dest='replace_parsed')
    parser.add_argument('--retry_failed',action='store_true',dest='retry_failed')
    parser.add_argument('--verbose',action='store_true',dest='verbose')

    parser.add_argument('--replace_paragraphs',action='store_true',dest='replace_paragraphs')
    # parser.add_argument('--skip_db_backup',action='store_true',dest='skip_db_backup')

    args = parser.parse_args()

    main(args)
