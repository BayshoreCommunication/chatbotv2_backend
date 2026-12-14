from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel


ChannelKey = Literal["messenger", "instagram", "whatsapp"]
AccountStatus = Literal["active", "disconnected", "token_expired"]


class AdminWebsiteWidgetStatus(BaseModel):
    """Website widget: customised in the dashboard, and whether real chats
    have come in from it (the only sign it is embedded on a site)."""
    customized: bool = False
    embed_type: Optional[str] = None
    settings_updated_at: Optional[datetime] = None
    conversations: int = 0
    last_chat_at: Optional[datetime] = None


class AdminChannelAccount(BaseModel):
    """One connected Page / Instagram account / WhatsApp number — never a token."""
    name: str = ""
    external_id: str = ""
    status: AccountStatus = "active"
    connected_at: Optional[datetime] = None


class AdminChannelStatus(BaseModel):
    channel: ChannelKey
    accounts: list[AdminChannelAccount] = []
    conversations: int = 0
    last_chat_at: Optional[datetime] = None


class AdminCompanyChannelsResponse(BaseModel):
    company_id: str
    website: AdminWebsiteWidgetStatus
    channels: list[AdminChannelStatus]
