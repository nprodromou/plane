# Copyright (c) 2023-present Plane Software, Inc. and contributors
# SPDX-License-Identifier: AGPL-3.0-only
# See the LICENSE file for details.

"""Concurrent creates under one ``(external_source, external_id)`` pair.

The public API refuses a second work item or comment under a pair the project
already holds, with 409 and the holder's id. Integrations dedupe through that
refusal. It used to be a check-then-insert (``.exists()``, then ``save()``), so
two creates in flight at the same instant both passed the check and both
inserted.

These tests make the race deterministic rather than hoping for a timing
window: a barrier inside ``save()`` holds the first request until the second
has also reached ``save()``. Without serialization both arrive and both insert.
With it the second request is held at the lock until the first commits, the
barrier times out, and the second sees the first row and returns 409.
"""

import threading
from unittest import mock

import pytest
from django.db import connection
from rest_framework import status
from rest_framework.test import APIClient

from plane.api.serializers import IssueCommentCreateSerializer, IssueSerializer
from plane.db.models import Issue, IssueComment, Project, ProjectMember, State

# Long enough that a request which can reach save() always does before the
# barrier gives up; short enough that the serialized case does not drag.
BARRIER_TIMEOUT_SECONDS = 2


@pytest.fixture
def project(db, workspace, create_user):
    project = Project.objects.create(
        name="Race Project",
        identifier="RP",
        workspace=workspace,
        created_by=create_user,
    )
    ProjectMember.objects.create(project=project, member=create_user, role=20, is_active=True)
    State.objects.create(name="Todo", project=project, workspace=workspace, group="backlog", default=True)
    return project


def _hold_in_save(serializer_class, barrier):
    """Patch ``serializer_class.save`` to wait at ``barrier`` before saving."""
    original_save = serializer_class.save

    def save(self, *args, **kwargs):
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        return original_save(self, *args, **kwargs)

    return mock.patch.object(serializer_class, "save", save)


def _post_concurrently(token, url, payload, count=2):
    """POST ``payload`` to ``url`` from ``count`` threads at once; return status codes."""
    statuses = []
    lock = threading.Lock()

    def worker():
        client = APIClient()
        client.credentials(HTTP_X_API_KEY=token)
        try:
            response = client.post(url, payload, format="json")
            with lock:
                statuses.append(response.status_code)
        finally:
            connection.close()

    threads = [threading.Thread(target=worker) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    return sorted(statuses)


@pytest.mark.contract
@pytest.mark.django_db(transaction=True)
class TestExternalIdCreateRace:
    def test_concurrent_work_item_creates_insert_one_row(self, api_token, workspace, project, mock_celery):
        url = f"/api/v1/workspaces/{workspace.slug}/projects/{project.id}/issues/"
        payload = {"name": "Synced item", "external_source": "github", "external_id": "issue-42"}
        barrier = threading.Barrier(2, timeout=BARRIER_TIMEOUT_SECONDS)

        with _hold_in_save(IssueSerializer, barrier):
            statuses = _post_concurrently(api_token.token, url, payload)

        assert statuses == [status.HTTP_201_CREATED, status.HTTP_409_CONFLICT]
        assert Issue.objects.filter(project=project, external_source="github", external_id="issue-42").count() == 1

    def test_concurrent_comment_creates_insert_one_row(self, api_token, workspace, project, create_user, mock_celery):
        issue = Issue.objects.create(name="Parent", workspace=workspace, project=project, created_by=create_user)
        url = f"/api/v1/workspaces/{workspace.slug}/projects/{project.id}/issues/{issue.id}/comments/"
        payload = {"comment_html": "<p>synced</p>", "external_source": "github", "external_id": "comment-7"}
        barrier = threading.Barrier(2, timeout=BARRIER_TIMEOUT_SECONDS)

        with _hold_in_save(IssueCommentCreateSerializer, barrier):
            statuses = _post_concurrently(api_token.token, url, payload)

        assert statuses == [status.HTTP_201_CREATED, status.HTTP_409_CONFLICT]
        assert (
            IssueComment.objects.filter(project=project, external_source="github", external_id="comment-7").count() == 1
        )

    def test_conflict_returns_the_holder_id(self, api_key_client, workspace, project, mock_celery):
        url = f"/api/v1/workspaces/{workspace.slug}/projects/{project.id}/issues/"
        payload = {"name": "Synced item", "external_source": "github", "external_id": "issue-43"}

        first = api_key_client.post(url, payload, format="json")
        second = api_key_client.post(url, payload, format="json")

        assert first.status_code == status.HTTP_201_CREATED
        assert second.status_code == status.HTTP_409_CONFLICT
        assert second.data["id"] == str(first.data["id"])

    def test_creates_without_a_pair_are_not_serialized_against_each_other(
        self, api_token, workspace, project, mock_celery
    ):
        """Only keyed creates take the lock: two plain creates still both land."""
        url = f"/api/v1/workspaces/{workspace.slug}/projects/{project.id}/issues/"
        barrier = threading.Barrier(2, timeout=BARRIER_TIMEOUT_SECONDS)

        with _hold_in_save(IssueSerializer, barrier):
            statuses = _post_concurrently(api_token.token, url, {"name": "Plain item"})

        assert statuses == [status.HTTP_201_CREATED, status.HTTP_201_CREATED]
        assert not barrier.broken, "plain creates should reach save() together, not wait on a lock"


@pytest.mark.contract
@pytest.mark.django_db(transaction=True)
class TestExternalIdNormalization:
    """The serializers strip surrounding whitespace from the pair before saving.

    The check and the lock have to use the stored value, or ``"github "`` locks
    and looks up one key while ``"github"`` is what lands in the row, and a
    repeat of the same request inserts a second row under the stored pair.
    """

    def test_sequential_work_item_creates_with_padded_pair_conflict(
        self, api_key_client, workspace, project, mock_celery
    ):
        url = f"/api/v1/workspaces/{workspace.slug}/projects/{project.id}/issues/"
        payload = {"name": "Synced item", "external_source": "github ", "external_id": " issue-44 "}

        first = api_key_client.post(url, payload, format="json")
        second = api_key_client.post(url, payload, format="json")

        assert first.status_code == status.HTTP_201_CREATED
        assert second.status_code == status.HTTP_409_CONFLICT
        assert second.data["id"] == str(first.data["id"])
        assert Issue.objects.filter(project=project, external_source="github", external_id="issue-44").count() == 1

    def test_sequential_comment_creates_with_padded_pair_conflict(
        self, api_key_client, workspace, project, create_user, mock_celery
    ):
        issue = Issue.objects.create(name="Parent", workspace=workspace, project=project, created_by=create_user)
        url = f"/api/v1/workspaces/{workspace.slug}/projects/{project.id}/issues/{issue.id}/comments/"
        payload = {"comment_html": "<p>synced</p>", "external_source": "github ", "external_id": " comment-8 "}

        first = api_key_client.post(url, payload, format="json")
        second = api_key_client.post(url, payload, format="json")

        assert first.status_code == status.HTTP_201_CREATED
        assert second.status_code == status.HTTP_409_CONFLICT
        assert second.data["id"] == str(first.data["id"])
        assert (
            IssueComment.objects.filter(project=project, external_source="github", external_id="comment-8").count() == 1
        )

    def test_concurrent_work_item_creates_with_padded_pair_insert_one_row(
        self, api_token, workspace, project, mock_celery
    ):
        url = f"/api/v1/workspaces/{workspace.slug}/projects/{project.id}/issues/"
        payload = {"name": "Synced item", "external_source": "github ", "external_id": " issue-45 "}
        barrier = threading.Barrier(2, timeout=BARRIER_TIMEOUT_SECONDS)

        with _hold_in_save(IssueSerializer, barrier):
            statuses = _post_concurrently(api_token.token, url, payload)

        assert statuses == [status.HTTP_201_CREATED, status.HTTP_409_CONFLICT]
        assert Issue.objects.filter(project=project, external_source="github", external_id="issue-45").count() == 1

    def test_concurrent_comment_creates_with_padded_pair_insert_one_row(
        self, api_token, workspace, project, create_user, mock_celery
    ):
        issue = Issue.objects.create(name="Parent", workspace=workspace, project=project, created_by=create_user)
        url = f"/api/v1/workspaces/{workspace.slug}/projects/{project.id}/issues/{issue.id}/comments/"
        payload = {"comment_html": "<p>synced</p>", "external_source": "github ", "external_id": " comment-9 "}
        barrier = threading.Barrier(2, timeout=BARRIER_TIMEOUT_SECONDS)

        with _hold_in_save(IssueCommentCreateSerializer, barrier):
            statuses = _post_concurrently(api_token.token, url, payload)

        assert statuses == [status.HTTP_201_CREATED, status.HTTP_409_CONFLICT]
        assert (
            IssueComment.objects.filter(project=project, external_source="github", external_id="comment-9").count() == 1
        )
