import os
import shutil
import tempfile

_tmp_dir = tempfile.mkdtemp()
TEST_DB_PATH = os.path.join(_tmp_dir, "pytest_medai.db")
shutil.copyfile("database.db", TEST_DB_PATH)
os.environ["MEDAI_DB_PATH"] = TEST_DB_PATH
