import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, BadZipFile
from tqdm import tqdm
from collections import Counter
import random

import regcomments.data.docket_archives as archives
import regcomments.config as config


# Build test sample
valid = set(config.format_priority)

content_dir = Path(config.data_dir)/'regulations_gov'/'comments'/'content'
save_dir = Path(config.project_dir)/'test'/'text_extraction'/'content'


os.makedirs(save_dir, exist_ok=True)

save_file = save_dir/'format_sample.zip'

extension_counts = Counter()
sample_counts = Counter()
with ZipFile(save_file, 'w', ZIP_DEFLATED) as save_zip:
    for docket_id in tqdm(archives.list_dockets(content_dir)):
        content_file = content_dir/f'{docket_id}.zip'
        try:
            with ZipFile(content_file, 'r', ZIP_DEFLATED) as content_zip:
                for f in content_zip.namelist():
                    id,extension = f.rsplit('.',1)

                    extension_counts[extension] += 1

                    if extension in valid:
                        if random.uniform(0,1) < 10**-sample_counts[extension]:
                            print(f)
                            bytes = content_zip.read(f)
                            save_zip.writestr(f,bytes)

                            sample_counts[extension] += 1
        except BadZipFile:
            continue

assert not valid ^ sample_counts.keys()

extension_counts.most_common()
sample_counts.most_common()
