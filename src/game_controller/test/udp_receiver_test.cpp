#include <arpa/inet.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <iostream>

#include "game_controller_udp.h"

int main()
{
    const int socket_fd = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in local{};
    local.sin_family = AF_INET;
    local.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t length = sizeof(local);
    if (socket_fd < 0 || bind(socket_fd, reinterpret_cast<sockaddr *>(&local), length) < 0 ||
        getsockname(socket_fd, reinterpret_cast<sockaddr *>(&local), &length) < 0)
    {
        std::cerr << "Cannot bind a local test socket\n";
        return 1;
    }

    game_controller_udp::setReceiveTimeout(socket_fd);
    sockaddr_in sender{};
    std::array<unsigned char, 4> buffer{};
    const auto start = std::chrono::steady_clock::now();
    const auto received = game_controller_udp::receiveDatagram(socket_fd, buffer.data(), buffer.size(), sender);
    if (received != -1 || (errno != EAGAIN && errno != EWOULDBLOCK) ||
        std::chrono::steady_clock::now() - start > std::chrono::seconds(2))
    {
        std::cerr << "Idle receiver did not wake up on timeout\n";
        return 1;
    }

    const unsigned char packet[] = {'R', 'G', 'm', 'e', 20};
    if (sendto(socket_fd, packet, sizeof(packet), 0, reinterpret_cast<sockaddr *>(&local), length) !=
            static_cast<ssize_t>(sizeof(packet)) ||
        game_controller_udp::receiveDatagram(socket_fd, buffer.data(), buffer.size(), sender) !=
            static_cast<ssize_t>(sizeof(packet)) ||
        sender.sin_addr.s_addr != local.sin_addr.s_addr || buffer[3] != 'e')
    {
        std::cerr << "Truncated datagram lost its original length, sender or prefix\n";
        return 1;
    }
    close(socket_fd);
    return 0;
}
