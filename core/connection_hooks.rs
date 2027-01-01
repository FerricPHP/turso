use std::any::Any;
use std::sync::Arc;

use crate::Connection;

pub type SavepointMemo = Arc<dyn Any + Send + Sync>;

pub trait ConnectionHooks: Send + Sync {
    /// A transaction with the changes of a statement or of several commits next. What belongs to
    /// it and isn't in the database yet can be written here, with nested statements. When this
    /// fails, the transaction is rolled back. (A virtual table's `xSync()` in SQLite.)
    fn before_commit(&self, _conn: &Arc<Connection>) -> crate::Result<()> {
        Ok(())
    }
    fn root_statement_ended(&self, conn: &Connection, failed: bool);
    fn transaction_rolled_back(&self, conn: &Connection);
    fn savepoint_created(&self, conn: &Connection) -> SavepointMemo;
    fn rolled_back_to_savepoint(&self, conn: &Connection, memo: &SavepointMemo);
}

/// The state that the owner of a connection gives it when the connection is created.
#[derive(Default)]
pub(crate) struct ConnectionContext {
    /// An arbitrary piece of context to store on the Connection. Can be used for session
    /// or transaction storage.
    pub(crate) value: Option<Arc<dyn Any + Send + Sync>>,
    pub(crate) hooks: Option<Arc<dyn ConnectionHooks>>,
}
