#TODO:EXPERIMENTAL
import os 

FOLDER_PATH = "/home/ivan/Documents/SS/ProstateMR/Databases/Promise12"

LIVECHALLENGE_TEST_DATA_DIR = os.path.join(FOLDER_PATH, "livechallenge_test_data")
TEST_DIR = os.path.join(FOLDER_PATH, "test_data")
TRAINING_DATA_DIR = os.path.join(FOLDER_PATH, "training_data")


def list_training_data()-> list:
    files_names = os.listdir(TRAINING_DATA_DIR)
    files_names.sort()
    for filename in files_names:
        print(filename)

    return files_names

def list_test_data()-> list:
    files_names = os.listdir(TEST_DIR)
    files_names.sort()
    for filename in files_names:
        print(filename)

    return files_names

def list_challenge_data()-> list:
    files_names = os.listdir(LIVECHALLENGE_TEST_DATA_DIR)
    files_names.sort()
    for filename in files_names:
        print(filename)

    return files_names

def list_files(path : str) ->list:
    """
    files sorted 
    """
    files_names = os.listdir(path)
    return sorted(files_names)

if __name__ == '__main__':
    print("\n\n\n---Traning---\n")
    list_training_data()
    print("\n\n\n---Test---\n")
    list_test_data()
    print("\n\n\n---challenge---\n")
    list_challenge_data()