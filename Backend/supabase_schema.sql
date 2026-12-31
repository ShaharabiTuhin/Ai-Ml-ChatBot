-- Ai-Ml-ChatBot — Supabase schema (login + per-user saved chats)
-- Run once: Supabase Dashboard -> SQL Editor -> New query -> paste -> Run.
-- Permission layer done right: Row Level Security (RLS) is ON and every
-- policy checks auth.uid() = user_id, so a user can only ever read/write
-- their OWN chats/messages, even with the public anon key in the browser.
-- Never put the service_role key in the frontend; it bypasses RLS.

create extension if not exists pgcrypto;

-- One row per conversation ---------------------------------------------
create table if not exists public.chats (
    id         uuid primary key default gen_random_uuid(),
    user_id    uuid not null references auth.users (id) on delete cascade,
    title      text not null default 'New chat',
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

-- One row per message ---------------------------------------------------
create table if not exists public.messages (
    id         uuid primary key default gen_random_uuid(),
    chat_id    uuid not null references public.chats (id) on delete cascade,
    user_id    uuid not null references auth.users (id) on delete cascade,
    role       text not null check (role in ('user', 'assistant')),
    content    text not null,
    created_at timestamptz not null default now()
);

create index if not exists chats_user_updated_idx
    on public.chats (user_id, updated_at desc);
create index if not exists messages_chat_created_idx
    on public.messages (chat_id, created_at asc);
create index if not exists messages_user_idx
    on public.messages (user_id);

-- Keep chats.updated_at fresh when a message arrives --------------------
create or replace function public.touch_chat_updated_at()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
begin
    update public.chats set updated_at = now() where id = new.chat_id;
    return new;
end;
$$;

drop trigger if exists messages_touch_chat on public.messages;
create trigger messages_touch_chat
    after insert on public.messages
    for each row execute function public.touch_chat_updated_at();

-- Row Level Security: own rows only -------------------------------------
alter table public.chats enable row level security;
alter table public.messages enable row level security;

drop policy if exists "chats_select_own" on public.chats;
create policy "chats_select_own" on public.chats
    for select using (auth.uid() = user_id);

drop policy if exists "chats_insert_own" on public.chats;
create policy "chats_insert_own" on public.chats
    for insert with check (auth.uid() = user_id);

drop policy if exists "chats_update_own" on public.chats;
create policy "chats_update_own" on public.chats
    for update using (auth.uid() = user_id)
    with check (auth.uid() = user_id);

drop policy if exists "chats_delete_own" on public.chats;
create policy "chats_delete_own" on public.chats
    for delete using (auth.uid() = user_id);

drop policy if exists "messages_select_own" on public.messages;
create policy "messages_select_own" on public.messages
    for select using (auth.uid() = user_id);

drop policy if exists "messages_insert_own" on public.messages;
create policy "messages_insert_own" on public.messages
    for insert with check (
        auth.uid() = user_id
        and exists (
            select 1 from public.chats
            where chats.id = messages.chat_id
              and chats.user_id = auth.uid()
        )
    );

drop policy if exists "messages_update_own" on public.messages;
create policy "messages_update_own" on public.messages
    for update using (auth.uid() = user_id)
    with check (auth.uid() = user_id);

drop policy if exists "messages_delete_own" on public.messages;
create policy "messages_delete_own" on public.messages
    for delete using (auth.uid() = user_id);

-- Optional: persistent Knowledge Base storage ---------------------------
-- Schema is ready so KB documents/chunks can move off Vercel's ephemeral
-- /tmp SQLite later. Writes are intentionally NOT granted to anon or
-- authenticated users: only the backend, using the service_role key in a
-- server-side env var (never in the frontend), may insert/delete. The
-- current backend still uses SQLite; see README "Knowledge Base".
create table if not exists public.kb_documents (
    id         uuid primary key default gen_random_uuid(),
    name       text not null,
    size_bytes bigint not null default 0,
    status     text not null default 'indexed',
    created_at timestamptz not null default now()
);

create table if not exists public.kb_chunks (
    id          uuid primary key default gen_random_uuid(),
    document_id uuid not null references public.kb_documents (id) on delete cascade,
    chunk_index integer not null,
    content     text not null,
    created_at  timestamptz not null default now()
);

create index if not exists kb_chunks_document_idx
    on public.kb_chunks (document_id, chunk_index asc);

alter table public.kb_documents enable row level security;
alter table public.kb_chunks enable row level security;

-- Logged-in users may see document names/status; chunk content is not
-- exposed to the browser (answers come from the backend).
drop policy if exists "kb_documents_select_authenticated" on public.kb_documents;
create policy "kb_documents_select_authenticated" on public.kb_documents
    for select to authenticated using (true);
-- No insert/update/delete policies for kb_* on purpose (service_role only).
