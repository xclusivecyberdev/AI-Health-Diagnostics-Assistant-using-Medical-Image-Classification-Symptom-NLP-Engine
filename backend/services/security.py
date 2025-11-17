"""
Security Service
Handles encryption, anonymization, and access control
"""
import hashlib
import secrets
import logging
from typing import Optional
from datetime import datetime, timedelta
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2
from cryptography.hazmat.backends import default_backend
import base64

from config.settings import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class SecurityService:
    """Handles security operations"""

    def __init__(self):
        """Initialize security service"""
        self.encryption_key = self._get_encryption_key()
        self.cipher_suite = Fernet(self.encryption_key)
        logger.info("Security service initialized")

    def _get_encryption_key(self) -> bytes:
        """Get or generate encryption key"""
        # In production, use a proper key management system
        password = settings.encryption_key.encode()
        salt = b'health_diagnostics_salt'  # Should be stored securely

        kdf = PBKDF2(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000,
            backend=default_backend()
        )

        key = base64.urlsafe_b64encode(kdf.derive(password))
        return key

    def encrypt_data(self, data: str) -> str:
        """
        Encrypt sensitive data

        Args:
            data: Plain text data

        Returns:
            Encrypted data as string
        """
        try:
            encrypted = self.cipher_suite.encrypt(data.encode())
            return encrypted.decode()
        except Exception as e:
            logger.error(f"Encryption error: {e}")
            raise

    def decrypt_data(self, encrypted_data: str) -> str:
        """
        Decrypt encrypted data

        Args:
            encrypted_data: Encrypted data string

        Returns:
            Decrypted plain text
        """
        try:
            decrypted = self.cipher_suite.decrypt(encrypted_data.encode())
            return decrypted.decode()
        except Exception as e:
            logger.error(f"Decryption error: {e}")
            raise

    def anonymize_id(self, patient_id: str) -> str:
        """
        Anonymize patient identifier

        Args:
            patient_id: Original patient ID

        Returns:
            Anonymized hash
        """
        # Use SHA-256 for one-way hashing
        hash_object = hashlib.sha256(patient_id.encode())
        anonymized = hash_object.hexdigest()

        logger.info(f"Anonymized patient ID")
        return anonymized

    def generate_secure_token(self, length: int = 32) -> str:
        """
        Generate secure random token

        Args:
            length: Token length in bytes

        Returns:
            Secure random token
        """
        return secrets.token_urlsafe(length)

    def hash_password(self, password: str) -> str:
        """
        Hash password for storage

        Args:
            password: Plain text password

        Returns:
            Hashed password
        """
        # Add salt and hash
        salt = secrets.token_hex(16)
        password_hash = hashlib.pbkdf2_hmac(
            'sha256',
            password.encode(),
            salt.encode(),
            100000
        )
        return f"{salt}${password_hash.hex()}"

    def verify_password(self, password: str, hashed: str) -> bool:
        """
        Verify password against hash

        Args:
            password: Plain text password to verify
            hashed: Stored password hash

        Returns:
            True if password matches
        """
        try:
            salt, password_hash = hashed.split('$')
            computed_hash = hashlib.pbkdf2_hmac(
                'sha256',
                password.encode(),
                salt.encode(),
                100000
            )
            return computed_hash.hex() == password_hash
        except Exception as e:
            logger.error(f"Password verification error: {e}")
            return False

    def sanitize_input(self, user_input: str) -> str:
        """
        Sanitize user input to prevent injection attacks

        Args:
            user_input: Raw user input

        Returns:
            Sanitized input
        """
        # Remove potentially dangerous characters
        dangerous_chars = ['<', '>', '"', "'", '&', ';', '`', '|']
        sanitized = user_input

        for char in dangerous_chars:
            sanitized = sanitized.replace(char, '')

        return sanitized.strip()

    def audit_log(
        self,
        user_id: Optional[str],
        action: str,
        resource: str,
        status: str,
        details: Optional[str] = None
    ):
        """
        Create audit log entry

        Args:
            user_id: User identifier
            action: Action performed
            resource: Resource accessed
            status: Action status (success/failure)
            details: Additional details
        """
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "user_id": user_id or "anonymous",
            "action": action,
            "resource": resource,
            "status": status,
            "details": details
        }

        # In production, send to secure audit logging system
        logger.info(f"AUDIT: {log_entry}")
