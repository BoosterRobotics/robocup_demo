#!/usr/bin/env python3
"""Control the installed PySoccer Agent through the robot's local manager.

Wire format and public fields follow BoosterAgent/install_agent_client.
This does not launch a second ROS process or send robot motion commands.
"""
import argparse
import json
import socket
import struct
import sys


DEFAULT_AGENT_ID = 'com.boosterobotics.pysoccer'
NO_ACTIVE_AGENT = 2004
MAX_RESPONSE = 16 * 1024 * 1024


def recv_exact(connection, size):
    result = bytearray()
    while len(result) < size:
        part = connection.recv(size - len(result))
        if not part:
            raise ConnectionError('Agent manager closed the connection before its full response')
        result.extend(part)
    return bytes(result)


def request(operation, params, *, port=6868, timeout=60):
    payload = json.dumps({
        'request': operation, 'params': params,
        'app_api_level': 130, 'app_platform': '',
    }).encode('utf-8')
    with socket.create_connection(('127.0.0.1', port), timeout=timeout) as connection:
        connection.sendall(struct.pack('<I', len(payload)) + payload)
        size = struct.unpack('<I', recv_exact(connection, 4))[0]
        if not 0 < size <= MAX_RESPONSE:
            raise ValueError(f'Invalid Agent manager response length: {size}')
        response = json.loads(recv_exact(connection, size))
    if not isinstance(response, dict):
        raise ValueError('Agent manager response must be a JSON object')
    return response


def require_success(response):
    # The official manager can return error_code=1 on success; use success.
    if response.get('success') is not True:
        raise RuntimeError(json.dumps(response, ensure_ascii=False))
    return response


def control(action, agent_id, rpc=request):
    if action == 'start':
        return require_success(rpc('start_agent', {'id': agent_id}))
    current = rpc('get_active_agent', {})
    if current.get('success') is not True and current.get('error_code') == NO_ACTIVE_AGENT:
        return current
    require_success(current)
    if action == 'status':
        return current
    active_id = current.get('result', {}).get('agent', {}).get('id')
    if active_id != agent_id:
        raise RuntimeError(f'Refusing to stop another Agent: active={active_id!r}, expected={agent_id!r}')
    # The manager's stop_agent operation targets its current active Agent.
    return require_success(rpc('stop_agent', {}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('status', 'start', 'stop'))
    parser.add_argument('--agent-id', default=DEFAULT_AGENT_ID)
    parser.add_argument('--port', type=int, default=6868)
    parser.add_argument('--timeout', type=float, default=60)
    args = parser.parse_args(argv)
    if not 0 < args.port < 65536 or args.timeout <= 0:
        parser.error('port must be 1..65535 and timeout must be positive')
    try:
        result = control(args.action, args.agent_id, lambda op, params: request(
            op, params, port=args.port, timeout=args.timeout))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError) as error:
        print(f'Agent manager: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
