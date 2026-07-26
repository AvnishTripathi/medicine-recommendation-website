from cryptography.fernet import Fernet
import os

class EncryptionManager:
    def __init__(self, key_file='secret.key'):
        self.key_file = key_file
        self.key = self._load_key()
        self.cipher = Fernet(self.key)

    def _load_key(self):
        if not os.path.exists(self.key_file):
            key = Fernet.generate_key()
            with open(self.key_file, 'wb') as key_file:
                key_file.write(key)
            return key
        else:
            with open(self.key_file, 'rb') as key_file:
                return key_file.read()

    def encrypt(self, data):
        if not data:
            return ""
        if isinstance(data, str):
            data = data.encode()
        return self.cipher.encrypt(data).decode()

    def decrypt(self, token):
        if not token:
            return ""
        try:
            if isinstance(token, str):
                token = token.encode()
            return self.cipher.decrypt(token).decode()
        except:
            # Fallback: return original if decryption fails (e.g. not encrypted)
            if isinstance(token, bytes):
                return token.decode()
            return token

# Global instance
cipher_suite = EncryptionManager()
