#pragma once

#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>

#include <cerrno>
#include <cstddef>
#include <system_error>

namespace game_controller_udp
{
// Periodic wake-ups let the receiver thread exit when the referee is offline.
inline void setReceiveTimeout(int socket)
{
    const timeval timeout{0, 200000};
    if (setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) < 0)
    {
        throw std::system_error(errno, std::generic_category(), "Cannot set the UDP receive timeout");
    }
}

// Linux MSG_TRUNC returns the original datagram length even when the receive
// buffer is smaller. This lets the decoder reject oversized packets.
inline ssize_t receiveDatagram(int socket, unsigned char *buffer, std::size_t size, sockaddr_in &sender)
{
    socklen_t length = sizeof(sender);
    return recvfrom(socket, buffer, size, MSG_TRUNC, reinterpret_cast<sockaddr *>(&sender), &length);
}
} // namespace game_controller_udp
