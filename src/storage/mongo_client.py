from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

from pymongo import MongoClient


def get_mongo_client(uri: str = "mongodb://localhost:27017") -> MongoClient:
    return MongoClient(uri)


def get_collection(
    client: MongoClient, db_name: str, collection_name: str
):
    return client[db_name][collection_name]


def insert_many(
    coll,
    docs: Iterable[Dict[str, Any]],
) -> None:
    if not docs:
        return
    coll.insert_many(list(docs), ordered=False)


def find_by_date_range(
    coll,
    date_field: str,
    start_date: Any,
    end_date: Any,
    extra_filter: Optional[Dict[str, Any]] = None,
):
    query: Dict[str, Any] = {
        date_field: {"$gte": start_date, "$lte": end_date},
    }
    if extra_filter:
        query.update(extra_filter)
    return coll.find(query)

