// "acc:u0": user accounts. One user, the one the title was started with (switch1_user_id, also
// what appletOE preselects), named "Player".
#include "horizon.h"

#include <string.h>

static int is_user(Req *r, uint32_t off) {
    return in_u64(r, off) == switch1_user_id[0] && in_u64(r, off + 8) == switch1_user_id[1];
}

// ProfileBase: user id, last edit timestamp, nickname[0x20].
static void out_profile_base(Req *r) {
    uint8_t *b = out_reserve(r, 0x38);
    memcpy(b, switch1_user_id, 16);
    memcpy(b + 0x18, "Player", 6);
}

static void profile_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: { // Get -> UserData (C buffer), ProfileBase
        Buf b = buf_out(r, 0);
        memset((void *)b.addr, 0, b.size); // UserData: no icon choice, colors or mii
        out_profile_base(r);
        return;
    }
    case 1: // GetBase
        out_profile_base(r);
        return;
    }
    unknown_cmd(self, r);
}

static void manager_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // CheckAvailability: no network service account
        return;
    }
    unknown_cmd(self, r);
}

static void list_users(Req *r) {
    Buf b = buf_out(r, 0);
    memset((void *)b.addr, 0, b.size);
    if (b.size >= 16) memcpy((void *)b.addr, switch1_user_id, 16);
}

static void acc_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // GetUserCount
        out_u32(r, 1);
        return;
    case 1: // GetUserExistence(uid)
        *(uint8_t *)out_reserve(r, 1) = (uint8_t)is_user(r, 0);
        return;
    case 2: // ListAllUsers
    case 3: // ListOpenUsers
    case 141: // ListQualifiedUsers
        list_users(r);
        return;
    case 4: // GetLastOpenedUser
        memcpy(out_reserve(r, 16), switch1_user_id, 16);
        return;
    case 5: // GetProfile(uid)
        if (!is_user(r, 0)) {
            r->rc = 0x1407c; // account: user not found
            return;
        }
        out_object(r, sobj_new("acc:IProfile", profile_handle, NULL));
        return;
    case 50: // IsUserRegistrationRequestPermitted
    case 150: // IsUserAccountSwitchLocked
        out_reserve(r, 1);
        return;
    case 100: // InitializeApplicationInfoV0
    case 140: // InitializeApplicationInfo
    case 160: // InitializeApplicationInfoV2
    case 110: // StoreSaveDataThumbnail
    case 111: // ClearSaveDataThumbnail
        return;
    case 101: // GetBaasAccountManagerForApplication(uid)
        out_object(r, sobj_new("acc:IManagerForApplication", manager_handle, NULL));
        return;
    }
    unknown_cmd(self, r);
}

SObj *srv_acc_open(void) { return sobj_new("acc:u0", acc_handle, NULL); }
