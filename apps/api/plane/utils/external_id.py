# Copyright (c) 2023-present Plane Software, Inc. and contributors
# SPDX-License-Identifier: AGPL-3.0-only
# See the LICENSE file for details.

# Python imports
import hashlib

# Django imports
from django.db import connection


def lock_external_id(model, project_id, external_source, external_id):
    """Serialize creates that carry the same external id and source in a project.

    The public API refuses a second row under a pair the project already holds
    by checking ``.exists()`` before ``save()``. Two creates in flight at once
    both pass that check and both insert. Taking this lock before the check
    closes the gap: the second request waits here until the first commits, then
    its check sees the first row.

    The lock is a transaction-level advisory lock, the same mechanism
    ``Issue.save`` uses for sequence ids, so it is released on commit or
    rollback. Call it inside ``transaction.atomic()``.
    """
    if not connection.in_atomic_block:
        raise RuntimeError("lock_external_id must be called inside transaction.atomic()")

    key = f"{model._meta.db_table}:{project_id}:{external_source}:{external_id}"
    lock_key = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], byteorder="big", signed=True)

    with connection.cursor() as cursor:
        cursor.execute("SELECT pg_advisory_xact_lock(%s)", [lock_key])
