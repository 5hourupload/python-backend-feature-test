# framework/utils/milvus_manager.py
import os
import time
import logging
from typing import Optional, Dict, Any
from pymilvus import connections, utility, Collection, FieldSchema, CollectionSchema, DataType
from framework.utils.container_utils import get_service_host

logger = logging.getLogger(__name__)


class MilvusConnectionManager:
    """Milvus connection manager with robust error handling and retry logic."""

    def __init__(self):
        self.connection_alias = "default"
        self.host = None
        self.port = None
        self.is_connected = False
        self.max_retries = 5
        self.retry_delay = 2.0

    def connect(self, max_retries: int = 5, retry_delay: float = 2.0) -> bool:
        """
        Establish connection to Milvus with retry logic.

        Args:
            max_retries: Maximum number of connection attempts
            retry_delay: Delay between retry attempts in seconds

        Returns:
            bool: True if connection successful, False otherwise
        """
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        # Determine connection parameters
        self.host = get_service_host("milvus", "localhost")
        self.port = os.environ.get("MILVUS_PORT", "19530")

        logger.info(f"Attempting to connect to Milvus at {self.host}:{self.port}")

        for attempt in range(max_retries):
            try:
                # Check if connection already exists
                if self.connection_alias in connections.list_connections():
                    logger.info(f"Connection '{self.connection_alias}' already exists, testing it...")
                    if self._test_connection():
                        self.is_connected = True
                        logger.info("✅ Existing Milvus connection is working")
                        return True
                    else:
                        # Disconnect and reconnect
                        logger.warning("Existing connection is not working, reconnecting...")
                        connections.disconnect(self.connection_alias)

                # Create new connection
                logger.info(f"Creating new Milvus connection (attempt {attempt + 1}/{max_retries})")
                connections.connect(
                    alias=self.connection_alias,
                    host=self.host,
                    port=self.port,
                    timeout=10  # 10 second timeout
                )

                # Test the connection
                if self._test_connection():
                    self.is_connected = True
                    logger.info(f"✅ Successfully connected to Milvus at {self.host}:{self.port}")
                    return True
                else:
                    raise Exception("Connection test failed")

            except Exception as e:
                logger.error(f"❌ Connection attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    logger.info(f"Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                    retry_delay *= 1.5  # Exponential backoff
                else:
                    logger.error(f"❌ Failed to connect to Milvus after {max_retries} attempts")

        self.is_connected = False
        return False

    def _test_connection(self) -> bool:
        """Test if the Milvus connection is working."""
        try:
            # Try to list collections as a connection test
            collections = utility.list_collections(using=self.connection_alias, timeout=5)
            logger.debug(f"Connection test successful. Found {len(collections)} collections")
            return True
        except Exception as e:
            logger.error(f"Connection test failed: {e}")
            return False

    def get_connection_info(self) -> Dict[str, Any]:
        """Get connection information and status."""
        return {
            "host": self.host,
            "port": self.port,
            "alias": self.connection_alias,
            "is_connected": self.is_connected,
            "available_connections": connections.list_connections()
        }

    def ensure_collection_exists(self, collection_name: str, schema: CollectionSchema) -> bool:
        """
        Ensure a collection exists, creating it if necessary.

        Args:
            collection_name: Name of the collection
            schema: Collection schema

        Returns:
            bool: True if collection exists or was created successfully
        """
        if not self.is_connected:
            logger.error("Cannot create collection - Milvus not connected")
            return False

        try:
            if utility.has_collection(collection_name, using=self.connection_alias):
                logger.info(f"Collection '{collection_name}' already exists")
                return True

            # Create collection
            logger.info(f"Creating collection '{collection_name}'")
            collection = Collection(
                name=collection_name,
                schema=schema,
                using=self.connection_alias,
                shards_num=2
            )

            logger.info(f"✅ Collection '{collection_name}' created successfully")
            return True

        except Exception as e:
            logger.error(f"❌ Failed to create collection '{collection_name}': {e}")
            return False

    def disconnect(self):
        """Disconnect from Milvus."""
        try:
            if self.connection_alias in connections.list_connections():
                connections.disconnect(self.connection_alias)
                logger.info(f"Disconnected from Milvus ({self.connection_alias})")
            self.is_connected = False
        except Exception as e:
            logger.error(f"Error disconnecting from Milvus: {e}")


# Global connection manager instance
milvus_manager = MilvusConnectionManager()