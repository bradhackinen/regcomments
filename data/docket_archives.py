import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, BadZipFile
from tempfile import TemporaryDirectory

"""
This file contains helper functions for saving and loading files from zipped
docket-level archives
"""


def list_dockets(dir):
    """
    Returns a list of available docket archives located in the dir
    """
    dockets = [f[:-4] for f in os.listdir(dir) if f.endswith('.zip')]
    return dockets


def iter_docket_files(dir, docket_ids=None, errors='warn',content=True):
    """
    Iterates over files available in given docket for the selected docType
    and folder
    """
    if errors not in ['raise', 'warn', 'skip']:
        raise ValueError('"errors" must be one of "raise", "warn", or "skip"')

    if docket_ids is None:
        docket_ids = list_dockets(dir)

    if isinstance(docket_ids,str):
        docket_ids = [docket_ids]

    for docket_id in docket_ids:
        docket_zip = Path(dir)/f'{docket_id}.zip'

        try:
            with ZipFile(docket_zip, 'r', ZIP_DEFLATED) as a:
                for f in a.namelist():
                    if content:
                        yield docket_id,f,a.read(f)
                    else:
                        yield docket_id,f

        except Exception as e:
            if errors == 'raise':
                raise Exception(f'Error reading {docket_zip}: {e}')
            elif errors == 'warn':
                print(f'Warning: Error reading {docket_zip}: {e}')


def add_docket_files(dir, docket_id, files=None, bytes=None):
    """
    Adds new files to a docket within a docType, creating a new docket archive
    if necessary. Can pass file paths or bytes.

    Arguments:
    --dir: The path to the directory containing the docket zip
    --docket_id: The docket to add to
    --files: A single file path, a list of file paths, or dict of arc_name:file_path pairs,
    --bytes: dictionary of arc_name:bytes pairs

    Note: Does not overwrite existing files of the same arc_name. To replace files
    you must delete them first.
    """
    if not (files or bytes):
        raise ValueError('Must pass either file paths or bytes')

    if isinstance(files,str):
        files = {os.path.basename(files):files}

    if not isinstance(files,dict):
        files = {os.path.basename(f):f for f in files if f not in existing}
        if len(new) < len(files):
            raise ValueError('files to be added must have unique names')

    docket_zip = Path(dir)/f'{docket_id}.zip'

    with ZipFile(docket_zip, 'a', ZIP_DEFLATED) as a:
        existing = set(a.namelist())

        if files:
            for arc_name,file_path in files.items():
                if arc_name not in existing:
                    a.write(file_path, arc_name)

        if bytes:
            for arc_name,bytes in bytes.items():
                if arc_name not in existing:
                    a.writestr(arc_name,bytes)



def remove_docket_files(dir, docket_id, files):
    """
    Removes files from a docket archive. If all files are deleted, the archive
    is removed.

    Note: Removing a small fraction of the files is an expensive operation
    because it requires extracting and re-compressing everything that will be
    kept.
    """

    docket_zip = Path(dir)/f'{docket_id}.zip'

    if files == 'all':
        os.remove(docket_zip)
        return

    existing = set(iter_docket_files(dir, [docket_id],content=False))
    files = set(files)

    for f in files - existing:
        print(f'Warning: {f} is not present in {docket_zip}')

    if existing & files:
        if existing - files:
            with TemporaryDirectory(dir=dir) as temp_dir:

                # Extract archive to temp folder
                with ZipFile(docket_zip, 'r') as a:

                    # "Remove" files by extracting only what we will keep
                    for f in a.namelist():
                        if f not in files:
                            a.extract(f, temp_dir)

                # Recompile archive in another temp directory
                with TemporaryDirectory(dir=dir) as temp_dir2:
                    new_docket_zip = Path(temp_dir2)/f'{docket_id}.zip'
                    with ZipFile(new_docket_zip, 'a', ZIP_DEFLATED) as a:
                        for f in os.listdir(temp_dir):
                            a.write(Path(temp_dir)/f, f)
                            print(f)
                        print(a.namelist())

                    # Copy over old archive
                    os.replace(new_docket_zip, docket_zip)
        else:
            # All files are being deleted - just remove the archive
            os.remove(docket_zip)


def extract_docket_files(dir, docket_id, destination):
    """
    Extracts all docket files to a destination folder
    """
    docket_zip = Path(dir)/f'{docket_id}.zip'

    with ZipFile(docket_zip, 'a') as a:
        a.extractall(destination)
