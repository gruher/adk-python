# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Preserve the prompt prefix when OpenAI settings or tools change.

Append configuration_update and additional_tools items instead of changing
earlier settings or tool definitions. Use tool_choice.allowed_tools to limit
which tools can be called without removing their definitions. This keeps
earlier input eligible for prompt cache reuse.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from dataclasses import field
import re
from typing import Any
from typing import TYPE_CHECKING

from ...events._rewind_events import _apply_rewinds
from ...events.event import Event

if TYPE_CHECKING:
  from ...agents.invocation_context import InvocationContext
  from ...models.llm_request import LlmRequest
  from ...models.llm_response import LlmResponse

_KEY = 'adk_openai_configuration'
# These standard-mode models default to medium. The update item requires a
# concrete effort even when the top-level request omitted the setting.
_FIELDS = {
    'reasoning': ('effort', 'medium'),
    'text': ('format', {'type': 'text'}),
}


@dataclass
class ConfigurationHistory:
  """Settings and tool updates to insert into this request and save after success."""

  context: InvocationContext
  metadata: dict[str, Any]
  # Saved records use event IDs. These keys are Python object IDs for
  # messages in this call.
  updates_before_content: dict[int, list[dict]] = field(default_factory=dict)
  content_ids_to_skip: set[int] = field(default_factory=set)
  # One call can both change settings and add tools, so it may need two records.
  updates: list[Event] = field(default_factory=list)

  async def commit(self, response: LlmResponse) -> None:
    """Save new updates and attach their history records after API success."""
    # Do not record changes from a failed API call.
    if response.error_code or not response.interaction_id:
      return
    for update in self.updates:
      await self.context.session_service.append_event(
          session=self.context.session, event=update
      )
    response.custom_metadata = {
        **(response.custom_metadata or {}),
        _KEY: self.metadata,
    }


def prepare_configuration_history(
    request: LlmRequest, api_kwargs: dict[str, Any], *, implicit_summary: bool
) -> ConfigurationHistory | None:
  """Prepare configuration updates and tool additions for this model call.

  Read the original and active settings from the session. Compare the
  requested settings with the active settings, then restore the original
  top-level effort, format, and tools in api_kwargs.

  Args:
    request: The messages and settings ADK prepared for this call.
    api_kwargs: OpenAI API arguments, modified to preserve original settings.
    implicit_summary: Whether ADK supplies the reasoning summary default.

  Returns:
    Updates to replay and records to save after API success, or None when
    this request cannot use automatic updates.
  """
  if request._get_history_context is None:
    return None
  model = api_kwargs['model']
  reasoning = api_kwargs.get('reasoning') or {}
  if (
      not re.fullmatch(
          r'gpt-6(?:-(?:astra|sol|luna)|\.1-sol)(?:-\d{4}-\d{2}-\d{2})?', model
      )
      or reasoning.get('mode', 'standard') != 'standard'
      or api_kwargs.get('truncation') == 'auto'
      or api_kwargs.get('context_management')
      or (api_kwargs.get('multi_agent') or {}).get('enabled')
      or api_kwargs.get('conversation')
      or api_kwargs.get('extra_body')
      or 'input' in api_kwargs
  ):
    return None

  context, content_by_event_id = request._get_history_context()
  events = _apply_rewinds(context.session.events)
  # Match saved event IDs to messages still included in this request.
  # A callback may have removed or replaced a message after history was built.
  selected = {id(content) for content in request.contents}
  content_ids_by_event_id = {
      key: id(value)
      for key, value in content_by_event_id.items()
      if id(value) in selected
  }
  owned = [
      e
      for e in events
      if e.author == context.agent.name
      and e.branch == context.branch
      and e.isolation_scope == context.isolation_scope
  ]
  records = {
      e.id: e.custom_metadata[_KEY]
      for e in owned
      if e.custom_metadata and isinstance(e.custom_metadata.get(_KEY), dict)
  }
  parent_id = api_kwargs.get('previous_response_id')
  parent = next(
      (
          event
          for event in reversed(owned)
          if event.interaction_id
          and (
              event.interaction_id == parent_id
              if parent_id
              else event.id in content_ids_by_event_id
          )
      ),
      None,
  )
  update_before_event_id = next(
      (
          e.id
          for e in reversed(events)
          if e.id in content_ids_by_event_id
          and e.invocation_id == context.invocation_id
          and (e.author == 'user' or e.get_function_responses())
      ),
      None,
  )
  requested_settings = {
      key: api_kwargs[key] for key in _FIELDS if api_kwargs.get(key) is not None
  }
  requested_tools = api_kwargs.get('tools') or []
  # Remember if the first call omitted tools entirely. Older sessions without
  # saved tool information have no tools key, so we leave their behavior alone.
  if isinstance(requested_tools, list) and all(
      tool.get('type') == 'function' for tool in requested_tools
  ):
    requested_settings['tools'] = api_kwargs.get('tools')
  if parent is None:
    # Do not infer a baseline from an external response ID or incomplete history.
    if (
        parent_id
        or not update_before_event_id
        or len(content_ids_by_event_id) != 1
    ):
      return None
    return ConfigurationHistory(
        context,
        {
            'baseline': deepcopy(requested_settings),
            'before': update_before_event_id,
            'model': model,
        },
    )

  # Responses point to the first response (the baseline) and to the last
  # update for each active field. Large schemas are stored only when changed.
  previous = records.get(parent.id, {})
  baseline_event_id = previous.get('root', parent.id)
  initial = records.get(baseline_event_id, {})
  if initial.get('model') != model or (
      not parent_id and initial['before'] not in content_ids_by_event_id
  ):
    return None
  baseline = initial['baseline']
  history = ConfigurationHistory(context, {'root': baseline_event_id})
  active_update_event_ids = {}
  # Tool additions build on one another. Keep every addition so a later
  # call still knows about tools introduced several turns ago.
  tool_update_event_ids = []
  if parent_id:
    active_update_event_ids.update(previous.get('active', {}))
    # OpenAI already has this response's additions. Read their saved records
    # so we recognize those tools without sending the same items again.
    tool_update_event_ids.extend(previous.get('tool_updates', []))
    if any(
        ref not in records
        for ref in [*active_update_event_ids.values(), *tool_update_event_ids]
    ):
      return None
    # Only the new turn (or new tool results) belongs after this parent.
    past_parent = False
    for event in events:
      if event.id in content_ids_by_event_id and (
          not past_parent or event.invocation_id != context.invocation_id
      ):
        history.content_ids_to_skip.add(content_ids_by_event_id[event.id])
      if event.id == parent.id:
        past_parent = True
  else:
    updates_by_content_id = {}
    for event_id, record in records.items():
      if (
          'item' in record
          and record.get('root') == baseline_event_id
          and record['before'] in content_ids_by_event_id
      ):
        updates_by_content_id.setdefault(
            content_ids_by_event_id[record['before']], []
        ).append(event_id)
    for content in request.contents:
      for event_id in updates_by_content_id.get(id(content), ()):
        item = records[event_id]['item']
        history.updates_before_content.setdefault(id(content), []).append(item)
        active_update_event_ids.update(
            {key: event_id for key in _FIELDS if key in item}
        )
        if item['type'] == 'additional_tools':
          tool_update_event_ids.append(event_id)

  new_tools = []
  restricted_tool_choice = None
  if 'tools' in baseline:
    # Combine the original tools with earlier additions so we only introduce
    # tools the model has not already received.
    active_tools = {tool['name']: tool for tool in baseline['tools'] or []}
    for event_id in tool_update_event_ids:
      active_tools.update(
          {tool['name']: tool for tool in records[event_id]['item']['tools']}
      )
    # Replacing a definition under the same name still needs the ordinary
    # request path. Removing a tool only changes which tools may be called.
    if 'tools' not in requested_settings:
      return None
    requested_by_name = {tool['name']: tool for tool in requested_tools}
    if any(
        name in active_tools and active_tools[name] != tool
        for name, tool in requested_by_name.items()
    ):
      return None
    new_tools = [
        tool for tool in requested_tools if tool['name'] not in active_tools
    ]
    if active_tools.keys() - requested_by_name.keys():
      # If tools are removed from this call, use tool_choice.allowed_tools to
      # allow only the requested tools while keeping earlier definitions intact.
      restricted_tool_choice = _restrict_tool_choice(
          api_kwargs.get('tool_choice', 'auto'), list(requested_by_name)
      )

  change = {}
  for key, (name, default) in _FIELDS.items():
    active = (baseline.get(key) or {}).get(name, default)
    if key in active_update_event_ids:
      active = records[active_update_event_ids[key]]['item'][key][name]
    # An omitted setting uses the default for this call.
    requested = (requested_settings.get(key) or {}).get(name, default)
    if requested != active:
      change[key] = {name: requested}

  if change or new_tools:
    # Keep caller-supplied histories and formats the update item cannot express
    # on their existing path. Only add an update at a fresh input boundary.
    if (
        not update_before_event_id
        or content_ids_by_event_id[update_before_event_id]
        != id(request.contents[-1])
        or content_ids_by_event_id[update_before_event_id]
        in history.content_ids_to_skip
        or (
            'text' in change
            and change['text']['format']['type'] not in ('text', 'json_schema')
        )
    ):
      return None
    items = [{'type': 'configuration_update', **change}] if change else []
    if new_tools:
      items.append(
          {'type': 'additional_tools', 'role': 'developer', 'tools': new_tools}
      )
    for item in items:
      history.updates_before_content.setdefault(
          content_ids_by_event_id[update_before_event_id], []
      ).append(item)
      # This record is saved after API success. Its 'before' field tells us
      # where to put the item when rebuilding the next request's history.
      update = Event(
          author=context.agent.name,
          invocation_id=context.invocation_id,
          branch=context.branch,
          isolation_scope=context.isolation_scope,
          custom_metadata={
              _KEY: {
                  'root': baseline_event_id,
                  'before': update_before_event_id,
                  'item': item,
              }
          },
      )
      history.updates.append(update)
      active_update_event_ids.update(
          {key: update.id for key in _FIELDS if key in item}
      )
      if item['type'] == 'additional_tools':
        tool_update_event_ids.append(update.id)
  history.metadata['active'] = active_update_event_ids
  if tool_update_event_ids:
    # Save references to the additions so later calls can find them without
    # copying every tool definition into each response's saved information.
    history.metadata['tool_updates'] = tool_update_event_ids
  if restricted_tool_choice is not None:
    api_kwargs['tool_choice'] = restricted_tool_choice
  _restore_baseline(api_kwargs, baseline, implicit_summary)
  return history


def _restrict_tool_choice(
    choice: str | dict[str, Any], tool_names: list[str]
) -> str | dict[str, Any]:
  """Limit this call to available tools while keeping the caller's choice rules."""
  if choice == 'none':
    return choice
  if isinstance(choice, dict):
    available = set(tool_names)
    if choice.get('type') != 'allowed_tools':
      if choice.get('type') == 'function' and choice['name'] not in available:
        raise ValueError(
            'tool_choice requires a function that is no longer available.'
        )
      return choice
    # An explicit allowed list can be narrowed, but must never be widened.
    allowed = [
        tool
        for tool in choice['tools']
        if tool.get('type') == 'function' and tool.get('name') in available
    ]
    mode = choice['mode']
  else:
    allowed = [{'type': 'function', 'name': name} for name in tool_names]
    mode = choice
  if not allowed:
    if mode == 'required':
      raise ValueError(
          'tool_choice requires a tool, but no allowed tools remain.'
      )
    # Old definitions remain in history even when the application removes all
    # tools. Explicitly prevent calls to them on this request.
    return 'none'
  return {'type': 'allowed_tools', 'mode': mode, 'tools': allowed}


def _restore_baseline(
    api_kwargs: dict, baseline: dict, implicit_summary: bool
) -> None:
  """Restore original top-level effort, format, and tools, including omissions."""
  # Keep the original tools here so an addition does not rewrite the start
  # of the model's context. New tools are carried in the conversation history.
  if 'tools' in baseline:
    if baseline['tools'] is None:
      api_kwargs.pop('tools', None)
    else:
      api_kwargs['tools'] = deepcopy(baseline['tools'])
  # Restore only update-managed fields. Independently configured options such
  # as text verbosity or a reasoning summary still belong to the caller.
  for key, (name, _) in _FIELDS.items():
    original = baseline.get(key, {})
    section = dict(api_kwargs.get(key) or {})
    restore = [name]
    if key == 'reasoning' and implicit_summary:
      # ADK synthesizes a summary option alongside an explicit effort.
      restore.append('summary')
    for field_name in restore:
      if field_name in original:
        section[field_name] = original[field_name]
      else:
        section.pop(field_name, None)
    if section or key in baseline:
      api_kwargs[key] = section
    else:
      api_kwargs.pop(key, None)
