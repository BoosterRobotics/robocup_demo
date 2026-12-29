#pragma once

// Map a detected shirt color to the configured team shirts.
#include <algorithm>
#include <array>
#include <iterator>
#include <string_view>

namespace bhuman_play_ball {
enum class Shirt { unknown, own, opponent };

inline int shirtColorId(std::string_view color) {
    constexpr std::array<std::string_view,10> names{
        "blue","red","yellow","black","white","green","orange","purple","brown","gray"};
    if (color=="cyan") color="blue";
    if (color=="magenta" || color=="pink") color="red";
    if (color=="grey") color="gray";
    const auto match=std::find(names.begin(),names.end(),color);
    return match==names.end() ? -1 : static_cast<int>(std::distance(names.begin(),match));
}

inline Shirt shirtForColorId(int id,const std::array<int,2>& own,const std::array<int,2>& other) {
    if (id<0) return Shirt::unknown;
    const bool ours=std::find(own.begin(),own.end(),id)!=own.end();
    const bool theirs=std::find(other.begin(),other.end(),id)!=other.end();
    if (ours==theirs) return Shirt::unknown;
    return ours?Shirt::own:Shirt::opponent;
}

inline Shirt shirt(std::string_view color,const std::array<int,2>& own,const std::array<int,2>& other) {
    return shirtForColorId(shirtColorId(color),own,other);
}

// A missing hue can bridge a short occlusion. A visible hue that the
// controller cannot assign must not inherit a receiver's lane exemption.
inline bool ambiguousShirtChange(Shirt previous,Shirt current,int color) {
    return previous==Shirt::own && current==Shirt::unknown && color>=0;
}
}  // namespace bhuman_play_ball
