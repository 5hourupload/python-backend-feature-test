# framework/utils/milvus_manager.py - Updated connection logic

import os
import logging
from typing import Optional, Dict, Any
from pymilvus import connections, utility, Collection
from pymilvus.exceptions import MilvusException

logger = logging.getLogger(__name__)


class MilvusConnectionManager:
    """Enhanced Milvus connection manager with local development priority."""

    def __init__(self):
        self.host: Optional[str] = None
        self.port: Optional[str] = None
        self.is_connected: bool = False
        self.connection_alias: str = "default"

    def connect(self, max_retries: int = 3, retry_delay: float = 2.0) -> bool:
        """
        Connect to Milvus with local development priority.

        Args:
            max_retries: Maximum number of connection attempts
            retry_delay: Delay between retry attempts

        Returns:
            bool: True if connection successful, False otherwise
        """
        # Connection priority order for local development
        connection_attempts = [
            # 1. Local development (highest priority)
            {"host": "localhost", "port": "19530", "description": "Local Milvus"},
            {"host": "127.0.0.1", "port": "19530", "description": "Local Milvus (IP)"},

            # 2. Environment variables (if explicitly set)
            {
                "host": os.environ.get("MILVUS_HOST", "localhost"),
                "port": os.environ.get("MILVUS_PORT", "19530"),
                "description": "Environment configured"
            },

            # 3. Docker compose service name (lowest priority)
            {"host": "milvus", "port": "19530", "description": "Docker Compose service"},
        ]

        # Remove duplicates while preserving order
        seen = set()
        unique_attempts = []
        for attempt in connection_attempts:
            key = (attempt["host"], attempt["port"])
            if key not in seen:
                seen.add(key)
                unique_attempts.append(attempt)

        logger.info("Attempting Milvus connection with local development priority...")

        for attempt_num in range(max_retries):
            for config in unique_attempts:
                host = config["host"]
                port = config["port"]
                description = config["description"]

                try:
                    logger.info(f"Attempt {attempt_num + 1}/{max_retries}: Trying {description} at {host}:{port}")

                    # Check if already connected to avoid multiple connections
                    if self.connection_alias in connections.list_connections():
                        logger.info(f"Disconnecting existing connection: {self.connection_alias}")
                        connections.disconnect(self.connection_alias)

                    # Attempt connection
                    connections.connect(
                        alias=self.connection_alias,
                        host=host,
                        port=port,
                        timeout=5.0  # Short timeout for quick failure
                    )

                    # Test the connection
                    collections = utility.list_collections(using=self.connection_alias)

                    # If we get here, connection is successful
                    self.host = host
                    self.port = port
                    self.is_connected = True

                    logger.info(f"✅ Successfully connected to Milvus at {host}:{port} ({description})")
                    logger.info(f"Found {len(collections)} existing collections")

                    return True

                except Exception as e:
                    logger.debug(f"Failed to connect to {host}:{port} ({description}): {e}")
                    # Continue to next attempt
                    continue

            if attempt_num < max_retries - 1:
                logger.info(f"All connection attempts failed. Retrying in {retry_delay} seconds...")
                import time
                time.sleep(retry_delay)

        logger.error("❌ Failed to connect to Milvus after all attempts")
        self.is_connected = False
        return False

    def disconnect(self) -> None:
        """Disconnect from Milvus."""
        try:
            if self.connection_alias in connections.list_connections():
                connections.disconnect(self.connection_alias)
                logger.info(f"Disconnected from Milvus ({self.connection_alias})")
            self.is_connected = False
        except Exception as e:
            logger.error(f"Error disconnecting from Milvus: {e}")

    def get_connection_info(self) -> Dict[str, Any]:
        """Get current connection information with only serializable data."""
        active_connections = connections.list_connections()
        return {
            "host": self.host,
            "port": self.port,
            "is_connected": self.is_connected,
            "connection_alias": self.connection_alias,
            "active_connections_count": len(active_connections),
            "active_connection_names": active_connections  # Just the connection names, not the objects
        }

    def ensure_collection_exists(self, collection_name: str, schema=None) -> bool:
        """
        Ensure a collection exists, creating it if necessary.

        Args:
            collection_name: Name of the collection
            schema: Collection schema (required for creation)

        Returns:
            bool: True if collection exists or was created successfully
        """
        try:
            if utility.has_collection(collection_name, using=self.connection_alias):
                logger.info(f"Collection '{collection_name}' already exists")
                return True

            if schema is None:
                logger.error(f"Cannot create collection '{collection_name}' - no schema provided")
                return False

            # Create collection
            collection = Collection(
                name=collection_name,
                schema=schema,
                using=self.connection_alias
            )

            logger.info(f"Created collection '{collection_name}'")
            return True

        except Exception as e:
            logger.error(f"Error ensuring collection '{collection_name}' exists: {e}")
            return False


# Global instance
milvus_manager = MilvusConnectionManager()