// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
Bullet 4 — Zero-exception status codes and thread-local error reporting.

Allows core Bullet 4 code to compile cleanly under -fno-exceptions while letting
higher-level wrappers (e.g. pybind11 in metamorphysics) inspect b4_GetLastError()
and surface structured errors at the boundary.
*/
#ifndef B4_COMMON_STATUS_H
#define B4_COMMON_STATUS_H

#include "bullet4/common/logging.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>

enum b4_Status
{
	B4_OK = 0,
	B4_ERR_INVALID_ARG = 1,
	B4_ERR_OUT_OF_MEMORY = 2,
	B4_ERR_CUDA = 3,
	B4_ERR_UNSUPPORTED = 4,
	B4_ERR_INTERNAL = 5,
};

typedef void (*b4_ErrorCallback)(b4_Status status, const char* message);

struct b4_LastErrorState
{
	b4_Status status = B4_OK;
	char message[256] = {};
};

inline b4_LastErrorState& b4_LastErrorStorage()
{
	thread_local b4_LastErrorState state;
	return state;
}

inline b4_ErrorCallback& b4_ErrorCallbackStorage()
{
	static b4_ErrorCallback cb = nullptr;
	return cb;
}

inline void b4_SetErrorCallback(b4_ErrorCallback cb) { b4_ErrorCallbackStorage() = cb; }

inline b4_Status b4_ReportError(b4_Status status, const char* message)
{
	b4_LastErrorState& s = b4_LastErrorStorage();
	s.status = status;
	if (message)
	{
		std::strncpy(s.message, message, sizeof(s.message) - 1);
		s.message[sizeof(s.message) - 1] = '\0';
	}
	else
	{
		s.message[0] = '\0';
	}
	if (b4_ErrorCallback cb = b4_ErrorCallbackStorage())
		cb(status, s.message);
	else
		b4_Error("Bullet4 error (%d): %s\n", static_cast<int>(status), s.message);
	return status;
}

inline b4_Status b4_ReportErrorf(b4_Status status, const char* fmt, ...)
{
	char buf[256];
	va_list args;
	va_start(args, fmt);
	std::vsnprintf(buf, sizeof(buf), fmt ? fmt : "", args);
	va_end(args);
	buf[sizeof(buf) - 1] = '\0';
	return b4_ReportError(status, buf);
}

inline b4_Status b4_GetLastErrorStatus() { return b4_LastErrorStorage().status; }
inline const char* b4_GetLastErrorMessage() { return b4_LastErrorStorage().message; }
inline void b4_ClearLastError()
{
	b4_LastErrorState& s = b4_LastErrorStorage();
	s.status = B4_OK;
	s.message[0] = '\0';
}

#endif  // B4_COMMON_STATUS_H
